import { useEffect, useRef } from "react";
import {
  Box3,
  BufferGeometry,
  Color,
  DirectionalLight,
  EdgesGeometry,
  Float32BufferAttribute,
  Group,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  Raycaster,
  Scene,
  Sphere,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { fetchMesh } from "./api";
import { KIND_COLORS, xrayOutline } from "./colors";
import { meshCache } from "./meshes";
import { poseToElements } from "./pose";
import { type MotionLine, type SceneItem, shownLabels } from "./scene";

const getMesh = meshCache(fetchMesh);
const geometries = new Map<string, Promise<BufferGeometry>>();

/** One shared three.js geometry per part_ref, built from its cached mesh. */
function geometryFor(partRef: string): Promise<BufferGeometry> {
  let geometry = geometries.get(partRef);
  if (geometry === undefined) {
    geometry = getMesh(partRef).then((mesh) => {
      const g = new BufferGeometry();
      g.setAttribute("position", new Float32BufferAttribute(mesh.vertices, 3));
      g.setAttribute("normal", new Float32BufferAttribute(mesh.normals, 3));
      g.setIndex(mesh.indices);
      return g;
    });
    geometries.set(partRef, geometry);
    geometry.catch(() => geometries.delete(partRef));
  }
  return geometry;
}

const edges = new Map<string, Promise<EdgesGeometry>>();
// Faces meeting at more than this angle get an outline edge; smooth curved
// faces, tessellated into many small triangles, do not.
const EDGE_ANGLE_DEG = 30;

/** One shared outline geometry per part_ref: the part's sharp edges. */
function edgesFor(partRef: string): Promise<EdgesGeometry> {
  let found = edges.get(partRef);
  if (found === undefined) {
    found = geometryFor(partRef).then((g) => new EdgesGeometry(g, EDGE_ANGLE_DEG));
    edges.set(partRef, found);
    found.catch(() => edges.delete(partRef));
  }
  return found;
}

const HIGHLIGHT = new Color("#3a3a3a");
const NO_GLOW = new Color("#000000");
// A pointer that moves less than this between press and release is a click, not an orbit.
const CLICK_SLOP_PX = 4;

interface Props {
  items: SceneItem[];
  motion: MotionLine[]; // ghost to new position, one per drawn ghost
  diffKey: string; // changes when another pair of commits is shown, to refit the camera
  highlighted: Set<string>;
  fitRequest: number; // bumped by the Fit button
  onPick: (key: string | null) => void;
  onError: (message: string) => void;
}

interface Stage {
  renderer: WebGLRenderer;
  labels: CSS2DRenderer;
  scene: Scene;
  camera: PerspectiveCamera;
  controls: OrbitControls;
  parts: Group;
  overlays: Group; // lines that are not parts: never picked or fitted
}

export default function Viewer3D({ items, motion, diffKey, highlighted, fitRequest, onPick, onError }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage | null>(null);
  const fitted = useRef<string | null>(null);
  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;
  // Read by the pointer handlers, which are set up once.
  const itemsRef = useRef(items);
  itemsRef.current = items;
  const highlightedRef = useRef(highlighted);
  highlightedRef.current = highlighted;
  const hovered = useRef<string | null>(null);

  // The renderer, camera and controls live as long as the component.
  useEffect(() => {
    const el = host.current!;
    const renderer = new WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setClearColor("#fafbfc");
    el.appendChild(renderer.domElement);
    const labels = new CSS2DRenderer();
    labels.domElement.className = "labels";
    el.appendChild(labels.domElement);

    const scene = new Scene();
    const camera = new PerspectiveCamera(40, 1, 0.1, 1e5);
    camera.up.set(0, 0, 1); // CAD models are Z up
    camera.position.set(300, -300, 240);
    scene.add(new HemisphereLight("#ffffff", "#8090a0", 1.6));
    const sun = new DirectionalLight("#ffffff", 1.6);
    sun.position.set(1, -2, 3);
    camera.add(sun); // light from the viewer's side, wherever they orbit
    scene.add(camera);
    const parts = new Group();
    scene.add(parts);
    const overlays = new Group();
    scene.add(overlays);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el;
      renderer.setSize(w, h);
      labels.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();

    let frame = 0;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      labels.render(scene, camera);
      frame = requestAnimationFrame(loop);
    };
    loop();

    // Picking: the nearest solid part under the pointer, else the nearest ghost.
    const down = new Vector2();
    const raycaster = new Raycaster();
    const partAt = (e: PointerEvent): string | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObjects(parts.children, false);
      const solid = hits.find((hit) => ((hit.object as Mesh).material as MeshStandardMaterial).opacity === 1);
      const hit = solid ?? hits[0];
      return hit ? (hit.object.userData.key as string) : null;
    };
    const onDown = (e: PointerEvent) => down.set(e.clientX, e.clientY);
    const onUp = (e: PointerEvent) => {
      if (down.distanceTo(new Vector2(e.clientX, e.clientY)) > CLICK_SLOP_PX) return;
      onPickRef.current(partAt(e));
    };
    const onMove = (e: PointerEvent) => {
      if (e.buttons !== 0) return; // orbiting
      const key = partAt(e);
      if (key === hovered.current) return;
      hovered.current = key;
      applyLabels(parts, shownLabels(itemsRef.current, highlightedRef.current, key));
    };
    const onLeave = () => {
      hovered.current = null;
      applyLabels(parts, shownLabels(itemsRef.current, highlightedRef.current, null));
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("pointerleave", onLeave);

    stage.current = { renderer, labels, scene, camera, controls, parts, overlays };
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointerup", onUp);
      renderer.domElement.removeEventListener("pointermove", onMove);
      renderer.domElement.removeEventListener("pointerleave", onLeave);
      clearParts(parts);
      clearOverlays(overlays);
      renderer.dispose();
      el.removeChild(renderer.domElement);
      el.removeChild(labels.domElement);
      stage.current = null;
    };
  }, []);

  // Rebuild the parts whenever the items change. Geometry is shared and cached;
  // only materials and labels are made per instance.
  useEffect(() => {
    const s = stage.current!;
    let stale = false;
    Promise.all(
      items.map(async (item) => {
        const outline = xrayOutline(item.look) === null ? null : await edgesFor(item.partRef);
        return [await geometryFor(item.partRef), outline] as const;
      }),
    )
      .then((found) => {
        if (stale) return;
        clearParts(s.parts);
        items.forEach((item, i) => s.parts.add(partMesh(item, ...found[i])));
        clearOverlays(s.overlays);
        const drawn = new Set(items.map((item) => item.key));
        const shown = motion.filter((line) => drawn.has(line.key));
        if (shown.length > 0) s.overlays.add(motionSegments(shown));
        applyHighlight(s.parts, highlighted);
        applyLabels(s.parts, shownLabels(items, highlighted, hovered.current));
        if (fitted.current !== diffKey) {
          fitted.current = diffKey;
          fit(s);
        }
      })
      .catch((e: Error) => onError(`could not load part meshes: ${e.message}`));
    return () => {
      stale = true;
    };
    // highlighted is left out on purpose: it has its own effect and must not rebuild the scene.
  }, [items, motion, diffKey, onError]);

  useEffect(() => {
    if (!stage.current) return;
    applyHighlight(stage.current.parts, highlighted);
    applyLabels(stage.current.parts, shownLabels(itemsRef.current, highlighted, hovered.current));
  }, [highlighted]);

  useEffect(() => {
    if (stage.current && fitRequest > 0) fit(stage.current);
  }, [fitRequest]);

  return <div className="viewport" ref={host} />;
}

function partMesh(item: SceneItem, geometry: BufferGeometry, outline: EdgesGeometry | null): Mesh {
  const translucent = item.look.opacity < 1;
  const material = new MeshStandardMaterial({
    color: item.look.color,
    opacity: item.look.opacity,
    transparent: translucent,
    // See-through parts must not hide the solid parts behind them.
    depthWrite: !translucent,
    metalness: 0.1,
    roughness: 0.7,
  });
  const mesh = new Mesh(geometry, material);
  mesh.matrixAutoUpdate = false;
  mesh.matrix.fromArray(poseToElements(item.pose));
  mesh.userData.key = item.key;
  mesh.renderOrder = translucent ? 1 : 0;
  const xray = xrayOutline(item.look);
  if (xray !== null && outline !== null) {
    // Not depth-tested and drawn last: the edges show through every other part.
    const lines = new LineSegments(
      outline,
      new LineBasicMaterial({ color: xray.color, opacity: xray.opacity, transparent: true, depthTest: false }),
    );
    lines.renderOrder = 2;
    mesh.add(lines);
  }
  if (item.label !== null) {
    const tag = document.createElement("div");
    tag.className = "part-label";
    tag.textContent = item.label;
    mesh.add(new CSS2DObject(tag));
  }
  return mesh;
}

/** Thin lines from each ghost to its part's new place, drawn over everything like the outlines. */
function motionSegments(lines: MotionLine[]): LineSegments {
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(lines.flatMap((line) => [...line.from, ...line.to]), 3));
  const material = new LineBasicMaterial({ color: KIND_COLORS.moved, depthTest: false, transparent: true, opacity: 0.9 });
  const segments = new LineSegments(geometry, material);
  segments.renderOrder = 3;
  return segments;
}

function clearOverlays(overlays: Group) {
  for (const child of [...overlays.children]) {
    const line = child as LineSegments;
    line.geometry.dispose();
    (line.material as LineBasicMaterial).dispose();
    overlays.remove(line);
  }
}

function clearParts(parts: Group) {
  for (const child of [...parts.children]) {
    const mesh = child as Mesh;
    (mesh.material as MeshStandardMaterial).dispose();
    for (const extra of [...mesh.children]) {
      mesh.remove(extra);
      if (extra instanceof CSS2DObject) extra.element.remove();
      // Outline geometry is shared and cached; only its material is per instance.
      if (extra instanceof LineSegments) (extra.material as LineBasicMaterial).dispose();
    }
    parts.remove(mesh);
  }
}

function applyHighlight(parts: Group, highlighted: Set<string>) {
  for (const child of parts.children) {
    const material = (child as Mesh).material as MeshStandardMaterial;
    material.emissive.copy(highlighted.has(child.userData.key) ? HIGHLIGHT : NO_GLOW);
  }
}

function applyLabels(parts: Group, shown: Set<string>) {
  for (const child of parts.children) {
    for (const extra of child.children) {
      if (extra instanceof CSS2DObject) extra.visible = shown.has(child.userData.key);
    }
  }
}

/** Point the camera at everything drawn, from the same viewing direction, so it all fits. */
function fit({ camera, controls, parts }: Stage) {
  const box = new Box3().setFromObject(parts);
  if (box.isEmpty()) return;
  const sphere = box.getBoundingSphere(new Sphere());
  const radius = Math.max(sphere.radius, 1);
  const distance = radius / Math.sin((camera.fov * Math.PI) / 360);
  const direction = new Vector3().subVectors(camera.position, controls.target).normalize();
  camera.position.copy(sphere.center).addScaledVector(direction, distance * 1.1);
  camera.near = distance / 100;
  camera.far = distance * 100;
  camera.updateProjectionMatrix();
  controls.target.copy(sphere.center);
  controls.update();
}
