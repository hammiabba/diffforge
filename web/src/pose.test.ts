import { Matrix4, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import { poseToElements, transformPoint } from "./pose";

// Turned 90 degrees about Z, then moved to (10, 20, 30).
const POSE = [
  [0, -1, 0, 10],
  [1, 0, 0, 20],
  [0, 0, 1, 30],
  [0, 0, 0, 1],
];

describe("poseToElements", () => {
  it("lists the pose column by column", () => {
    expect(poseToElements(POSE)).toEqual([0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1]);
  });

  it("places a point in three.js exactly where the pose does", () => {
    const matrix = new Matrix4().fromArray(poseToElements(POSE));
    const placed = new Vector3(1, 2, 3).applyMatrix4(matrix);
    expect(placed.toArray()).toEqual(transformPoint(POSE, [1, 2, 3]));
    expect(placed.toArray()).toEqual([8, 21, 33]);
  });

  it("refuses anything but a 4x4 matrix", () => {
    expect(() => poseToElements([[1, 0, 0]])).toThrow("4x4");
    expect(() => poseToElements(POSE.map((row) => row.slice(0, 3)))).toThrow("4x4");
  });
});
