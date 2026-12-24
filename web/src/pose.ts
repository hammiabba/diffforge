import type { Pose } from "./api";

/**
 * A 4x4 pose from the API (a list of rows, mm) as the 16 column-major numbers
 * three.js keeps in Matrix4.elements. The API's poses are rigid, so this only
 * reorders; it checks the shape so a malformed pose fails loudly instead of
 * drawing a part in the wrong place.
 */
export function poseToElements(pose: Pose): number[] {
  if (pose.length !== 4 || pose.some((row) => row.length !== 4)) {
    throw new Error("a pose must be a 4x4 matrix");
  }
  const elements: number[] = [];
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) elements.push(pose[row][col]);
  }
  return elements;
}

/** Apply a pose to a point, for checks that do not need three.js. */
export function transformPoint(pose: Pose, [x, y, z]: [number, number, number]): [number, number, number] {
  const out = [0, 1, 2].map((row) => pose[row][0] * x + pose[row][1] * y + pose[row][2] * z + pose[row][3]);
  return [out[0], out[1], out[2]];
}
