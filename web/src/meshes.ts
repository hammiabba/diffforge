import type { Mesh } from "./api";

/**
 * A mesh fetcher that asks the server once per part_ref. Identical parts share
 * a PartRecord, so ten bolts cost one request. A failed fetch is forgotten so
 * the next request can retry it.
 */
export function meshCache(fetchMesh: (partRef: string) => Promise<Mesh>): (partRef: string) => Promise<Mesh> {
  const cache = new Map<string, Promise<Mesh>>();
  return (partRef) => {
    let mesh = cache.get(partRef);
    if (mesh === undefined) {
      mesh = fetchMesh(partRef);
      cache.set(partRef, mesh);
      mesh.catch(() => cache.delete(partRef));
    }
    return mesh;
  };
}
