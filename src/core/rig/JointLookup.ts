import type { JointDef } from '../types.ts';

/**
 * Index of the first joint matching the earliest pattern that matches anything, else -1.
 * Patterns are in preference order, so hierarchy order does not decide between
 * e.g. Spine and Chest, or Root and Hips.
 */
export function findJointByPriority(
  joints: readonly JointDef[],
  ...patterns: readonly RegExp[]
): number {
  for (const pattern of patterns) {
    const idx = joints.findIndex((j) => pattern.test(j.name));
    if (idx >= 0) return idx;
  }
  return -1;
}
