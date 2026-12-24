import { describe, expect, it, vi } from "vitest";
import type { Mesh } from "./api";
import { meshCache } from "./meshes";

const mesh = (part_ref: string): Mesh => ({ part_ref, frame: "canonical", vertices: [], normals: [], indices: [] });

describe("meshCache", () => {
  it("fetches each part_ref once, however many instances ask", async () => {
    const fetchMesh = vi.fn(async (ref: string) => mesh(ref));
    const get = meshCache(fetchMesh);
    const found = await Promise.all([get("a"), get("a"), get("b"), get("a")]);
    expect(found.map((m) => m.part_ref)).toEqual(["a", "a", "b", "a"]);
    expect(fetchMesh.mock.calls.map(([ref]) => ref)).toEqual(["a", "b"]);
  });

  it("retries a part whose fetch failed", async () => {
    const fetchMesh = vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValue(mesh("a"));
    const get = meshCache(fetchMesh);
    await expect(get("a")).rejects.toThrow("offline");
    await expect(get("a")).resolves.toEqual(mesh("a"));
    expect(fetchMesh).toHaveBeenCalledTimes(2);
  });
});
