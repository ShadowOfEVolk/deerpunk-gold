//! Torso twist: split a yaw over a biped's pelvis→spine chain and compensate
//! the head/neck, so the legs can follow the movement direction while the head
//! keeps its world facing. Pure math and the bone-chain record — no game
//! policy (thresholds, limits, smoothing) lives here.

use glam::{Quat, Vec3};

/// One torso twist joint: the bone and the model-up direction (`+Z`, model
/// space) expressed in the bone's PARENT frame — the frame an additive
/// `PoseOverride` delta acts in. GoldSrc rest rotations
/// tilt the parent frames (a spine's parent frame is the pelvis, whose local
/// `+X` is the model up, not its `+Z`), so a bare `from_rotation_z` swings the
/// whole upper body sideways instead of twisting it.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct TwistJoint {
    pub bone: u32,
    pub axis: [f32; 3],
}

/// One look joint: the bone and the model-up (yaw) / model-right (`+X`, pitch)
/// directions in its parent frame — the axes the view convention
/// `Rz(-yaw)·Rx(pitch)` is built from. The parent frame must be the one the
/// engine poses the bone in (`delta × sampled` acts in the parent's
/// CURRENT-clip frame, not its rest frame): model-up survives a parent yaw but
/// model-right does not, so a rest-frame pitch axis rolls the head.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct LookJoint {
    pub bone: u32,
    pub yaw_axis: [f32; 3],
    pub pitch_axis: [f32; 3],
}

/// One biped's torso twist chain and look pair, in skeleton (joint) order.
#[derive(Clone, Debug, PartialEq)]
pub struct YawBones {
    /// Pelvis → last spine bone below the neck (root → chest). `chain[0]`
    /// roots both legs, so a rotation on it swings them; the rest carries the
    /// twist up to the chest.
    pub chain: Vec<TwistJoint>,
    /// Look-driver pair: "Bip01 Head" and "Bip01 Neck" (the head's parent).
    pub head: LookJoint,
    pub neck: LookJoint,
}

/// Rotation of `angle` about `axis` (in the bone's parent frame), turning the
/// bone's children to the RIGHT — the model's yaw convention (`Rz(-yaw)`).
pub fn twist(axis: [f32; 3], angle: f32) -> Quat {
    Quat::from_axis_angle(Vec3::from_array(axis), -angle)
}

/// Look delta of one bone: yaw about the model up, pitch about the model
/// right — the view convention `Rz(-yaw)·Rx(pitch)` carried onto the joint's
/// own parent-frame axes (which must be the parent's POSED frame, see
/// [`LookJoint`]).
pub fn look_delta(joint: &LookJoint, yaw: f32, pitch: f32) -> Quat {
    Quat::from_axis_angle(Vec3::from_array(joint.yaw_axis), -yaw)
        * Quat::from_axis_angle(Vec3::from_array(joint.pitch_axis), pitch)
}

/// Longest chain resolved (pelvis + spine bones); a caller's stack buffer for
/// [`distribute_yaw`] must hold this many.
pub const YAW_CHAIN_MAX: usize = 8;

/// Per-depth decay of the twist shares: hips get the most, the chest the least
/// (geometric, so every chain length has the same shape).
const SHARE_DECAY: f32 = 0.6;

/// Split `total` over an `n`-joint chain root→chest, one angle per joint into
/// `out`. The legs hang off `chain[0]`, so it takes the FULL total (they face
/// the movement exactly); the remaining spine bones counter-rotate by
/// `(1 − chest_follow)·total` with a share that decays root→chest, so the chest
/// ends at `chest_follow·total` — trailing the hips but not glued to the aim.
/// Returns the chest angle (the chain sum), for [`yaw_compensation`]. An empty
/// `out` is a no-op; a 1-bone chain cannot trail (`chest = total`).
pub fn distribute_yaw(total: f32, out: &mut [f32], chest_follow: f32) -> f32 {
    let n = out.len();
    if n == 0 {
        return 0.0;
    }
    out[0] = total;
    if n == 1 {
        return total;
    }
    // Spine counter-rotation: the last spine bone absorbs the rounding so the
    // chest lands exactly on `chest_follow · total`.
    let counter = (1.0 - chest_follow) * total;
    let mut w = 1.0f32;
    let mut wsum = 0.0f32;
    for o in out[1..].iter_mut() {
        *o = w;
        wsum += w;
        w *= SHARE_DECAY;
    }
    let mut acc = 0.0f32;
    for o in out[1..n - 1].iter_mut() {
        *o = -*o / wsum * counter;
        acc += *o;
    }
    out[n - 1] = -counter - acc;
    total - counter
}

/// Head/neck compensation for a chain twist of `total`: the negated total, so
/// a head whose ancestors add `total` keeps its world facing. Split 60% head /
/// 40% neck. Returns `(head, neck)`.
pub fn yaw_compensation(total: f32) -> (f32, f32) {
    (-0.6 * total, -0.4 * total)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Legs first: `chain[0]` takes the full total, the spine counters it and
    /// the chain sums to `chest_follow · total` (a 1-bone chain cannot trail).
    /// Zero input gives all zeros; works for every chain length 1..=5.
    #[test]
    fn split_puts_legs_on_movement_and_chest_behind() {
        let follow = 0.35f32;
        for n in 1..=5usize {
            let mut out = [0.0f32; YAW_CHAIN_MAX];
            for &total in &[0.0f32, 0.7, -1.2, 70.0_f32.to_radians()] {
                let chest = distribute_yaw(total, &mut out[..n], follow);
                assert_eq!(out[0], total, "n={n}: pelvis takes the full total");
                let sum: f32 = out[..n].iter().sum();
                let want = if n == 1 { total } else { follow * total };
                assert!((sum - want).abs() < 1e-5, "n={n} total={total}: sum {sum}");
                assert!((chest - want).abs() < 1e-5, "n={n} chest {chest}");
                if total == 0.0 {
                    assert!(out[..n].iter().all(|v| *v == 0.0), "n={n}: {out:?}");
                }
                if n > 1 {
                    let spine: f32 = out[1..n].iter().sum();
                    assert!(
                        (spine - (follow - 1.0) * total).abs() < 1e-5,
                        "n={n}: spine counters {spine}"
                    );
                }
            }
        }
    }

    /// `twist` is a rotation about the GIVEN axis (not local Z): the sign
    /// turns children right (`Rz(-angle)`), and the axis is preserved.
    #[test]
    fn twist_uses_the_given_axis() {
        let q = twist([1.0, 0.0, 0.0], 0.3);
        // Rotation about +X by −0.3: qx = −sin(0.15), no y/z.
        assert!((q.x + 0.15_f32.sin()).abs() < 1e-6, "qx {}", q.x);
        assert!(q.y.abs() < 1e-6 && q.z.abs() < 1e-6);
        // Canonical up: matches the old `from_rotation_z(-angle)`.
        let old = Quat::from_rotation_z(-0.7);
        let new = twist([0.0, 0.0, 1.0], 0.7);
        assert!((old.dot(new).abs() - 1.0).abs() < 1e-6);
    }

    /// `look_delta` with canonical axes is exactly `Rz(-yaw)·Rx(pitch)`.
    #[test]
    fn look_delta_is_the_view_convention_on_canonical_axes() {
        let j = LookJoint {
            bone: 0,
            yaw_axis: [0.0, 0.0, 1.0],
            pitch_axis: [1.0, 0.0, 0.0],
        };
        for (yaw, pitch) in [(0.0, 0.0), (0.4, -0.2), (-1.1, 0.9)] {
            let want = Quat::from_rotation_z(-yaw) * Quat::from_rotation_x(pitch);
            assert!(
                (look_delta(&j, yaw, pitch).dot(want).abs() - 1.0).abs() < 1e-6,
                "yaw {yaw} pitch {pitch}"
            );
        }
    }

    /// Compensation is the negated chest angle, 60/40 — chain + compensation
    /// is a zero net head rotation.
    #[test]
    fn compensation_cancels_the_chain() {
        let (total, follow) = (0.9f32, 0.35f32);
        let mut chain = [0.0f32; YAW_CHAIN_MAX];
        let chest = distribute_yaw(total, &mut chain[..5], follow);
        let (head, neck) = yaw_compensation(chest);
        assert!((head - (-0.6 * chest)).abs() < 1e-6);
        assert!((neck - (-0.4 * chest)).abs() < 1e-6);
        let net: f32 = chain[..5].iter().sum::<f32>() + head + neck;
        assert!(net.abs() < 1e-5, "net {net}");
    }
}
