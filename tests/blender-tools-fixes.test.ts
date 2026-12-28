import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { writeFileSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('build_control_rig.py: 4-bone leg chain targets Foot_* (not Toe_*) with ikBone=LowerLeg_* and chainCount=2', () => {
  const metaPath = join(tmpdir(), `abs-rig-meta-${Date.now()}.json`);
  const meta = {
    bindPose: 'a_pose',
    limbChains: {
      armL: ['UpperArm_L', 'LowerArm_L', 'Hand_L'],
      armR: ['UpperArm_R', 'LowerArm_R', 'Hand_R'],
      legL: ['UpperLeg_L', 'LowerLeg_L', 'Foot_L', 'Toe_L'],
      legR: ['UpperLeg_R', 'LowerLeg_R', 'Foot_R', 'Toe_R'],
    },
    morphNames: ['happy', 'blinkLeft'],
  };
  writeFileSync(metaPath, JSON.stringify(meta), 'utf-8');
  try {
    const out = execFileSync('python', ['tools/blender/build_control_rig.py', '--meta', metaPath, '--dry-run'], {
      encoding: 'utf-8',
    });
    const plan = JSON.parse(out) as {
      ikChains: Array<{
        id: string;
        ikBone: string;
        endBone: string;
        targetBone: string;
        chainCount: number;
      }>;
    };
    const legL = plan.ikChains.find((c) => c.id === 'legL');
    const legR = plan.ikChains.find((c) => c.id === 'legR');
    const armL = plan.ikChains.find((c) => c.id === 'armL');
    assert.ok(legL && legR && armL);
    assert.equal(legL.ikBone, 'LowerLeg_L');
    assert.equal(legL.endBone, 'Foot_L');
    assert.equal(legL.chainCount, 2);
    assert.equal(legR.ikBone, 'LowerLeg_R');
    assert.equal(legR.endBone, 'Foot_R');
    assert.equal(legR.chainCount, 2);
    assert.equal(armL.ikBone, 'LowerArm_L');
    assert.equal(armL.endBone, 'Hand_L');
    assert.equal(armL.chainCount, 2);
  } finally {
    unlinkSync(metaPath);
  }
});

test('tools/blender/*.py compile cleanly with Python 3', () => {
  execFileSync('python', ['-m', 'py_compile', 'tools/blender/build_control_rig.py', 'tools/blender/export_archetype.py'], {
    encoding: 'utf-8',
  });
});
