using System.Collections.Generic;
using UnityEngine;

namespace PogoCat
{
    /// <summary>
    /// Arms and legs of the people when the game itself moves them (at the wheel, and the planted feet of Salem). Same rules as Source_Art/Human/pose.py: every big joint has a half-way bone
    /// that keeps its volume, the turn of the forearm is spread from the shoulder to the wrist, the collarbone follows the arm, and a wrist never bends further than it can.
    /// All rotations are measured from the rest pose, in the space of the model.
    /// </summary>
    public class HumanLimbs
    {
        class Bone { public Transform t; public Quaternion rest; public Vector3 at; }
        readonly Dictionary<string, Bone> b = new Dictionary<string, Bone>(); readonly Transform model; static readonly string[] Side = { ".L", ".R" }, LegBones = { "hip", "upperleg", "knee", "lowerleg", "foot" }; readonly Bone[][] legs = new Bone[2][]; public readonly float[] twist = new float[2], bend = new float[2], reach = new float[2];
        const float MaxBend = 46;

        public HumanLimbs(Transform model)
        {
            this.model = model; foreach (var s in model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var bind = s.sharedMesh.bindposes; var bones = s.bones; Matrix4x4 toModel = model.worldToLocalMatrix * s.transform.localToWorldMatrix;
                for (int i = 0; i < bones.Length; i++) { if (bones[i] == null || b.ContainsKey(bones[i].name)) continue; var m = toModel * bind[i].inverse; b[bones[i].name] = new Bone { t = bones[i], rest = Quaternion.LookRotation(m.GetColumn(2), m.GetColumn(1)), at = m.GetPosition() }; }
            }
            for (int s = 0; s < 2; s++) { legs[s] = new Bone[5]; for (int i = 0; i < 5; i++) b.TryGetValue(LegBones[i] + Side[s], out legs[s][i]); }
        }
        public bool Ready => b.ContainsKey("deltoid.L") && b.ContainsKey("wrist.R");
        Quaternion D(string n) => Quaternion.Inverse(model.rotation) * b[n].t.rotation * Quaternion.Inverse(b[n].rest);
        void Set(string n, Quaternion d) { if (b.TryGetValue(n, out var x)) Set(x, d); }
        void Set(Bone x, Quaternion d) { if (x != null) x.t.rotation = model.rotation * d * x.rest; }
        Vector3 Pos(string n) => model.InverseTransformPoint(b[n].t.position);
        static float Ss(float a, float c, float x) { x = Mathf.Clamp01((x - a) / (c - a)); return x * x * (3 - 2 * x); }
        static Quaternion Half(Quaternion q) => Quaternion.Slerp(Quaternion.identity, q, 0.5f);
        static float Turn(Quaternion q, Vector3 axis) { float g = 2 * Mathf.Atan2(Vector3.Dot(new Vector3(q.x, q.y, q.z), axis), q.w) * Mathf.Rad2Deg; return Mathf.Repeat(g + 180, 360) - 180; }

        static void Reach(Vector3 a, float l1, float l2, Vector3 target, Vector3 pole, out Vector3 up, out Vector3 low)
        {
            Vector3 v = target - a; float d = Mathf.Clamp(v.magnitude, Mathf.Abs(l1 - l2) + 0.002f, l1 + l2 - 0.002f); v.Normalize(); Vector3 n = Vector3.ProjectOnPlane(pole, v).normalized; float k = Mathf.Clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1); Vector3 e = v * (k * l1) + n * (Mathf.Sqrt(1 - k * k) * l1); up = e.normalized; low = (v * d - e).normalized;
        }

        /// <summary>Puts one hand on its place. Everything in world space; w blends from the pose of the clip.</summary>
        public void Arm(int s, Vector3 wrist, Vector3 finger, Vector3 back, Vector3 pole, float w)
        {
            string S = Side[s]; Quaternion inv = Quaternion.Inverse(model.rotation); wrist = model.InverseTransformPoint(wrist); finger = inv * finger; back = inv * back; pole = inv * pole;
            Vector3 X0 = (b["lowerarm" + S].at - b["upperarm" + S].at).normalized, Z0 = Vector3.ProjectOnPlane(Vector3.up, X0).normalized; float l1 = (b["lowerarm" + S].at - b["upperarm" + S].at).magnitude, l2 = (b["hand" + S].at - b["lowerarm" + S].at).magnitude;
            Quaternion now = D("hand" + S), want = Quaternion.LookRotation(finger, back) * Quaternion.Inverse(Quaternion.LookRotation(X0, Z0)); want = Quaternion.Slerp(now, want, w); wrist = Vector3.Lerp(Pos("hand" + S), wrist, w); finger = want * X0;
            // collarbone
            Quaternion C0 = D("chest"), clip = D("shoulder" + S); Reach(Pos("upperarm" + S), l1, l2, wrist, pole, out Vector3 up, out _); Vector3 h = Quaternion.Inverse(C0) * up; Vector3 flat = new Vector3(Mathf.Sign(X0.x), 0, 0);
            Quaternion rule = C0 * Quaternion.AngleAxis(24 * Ss(0.25f, 1, h.z) - 10 * Ss(0.25f, 1, -h.z), Vector3.Cross(flat, Vector3.forward)) * Quaternion.AngleAxis(26 * Ss(-0.15f, 0.95f, h.y), Vector3.Cross(flat, Vector3.up)); Quaternion C = Quaternion.Slerp(clip, rule, w); Set("shoulder" + S, C);
            Vector3 sh = Pos("upperarm" + S); reach[s] = Vector3.Distance(sh, wrist) / (l1 + l2); Reach(sh, l1, l2, wrist, pole, out up, out Vector3 low); if (w < 0.999f) { Vector3 e0 = (Pos("lowerarm" + S) - sh).normalized; Reach(sh, l1, l2, wrist, Vector3.Slerp(e0, pole.normalized, w), out up, out low); }
            Quaternion U = Quaternion.FromToRotation(C * X0, up) * C, L = Quaternion.FromToRotation(up, low) * U; float g = Vector3.Angle(low, finger); if (g > MaxBend) { Vector3 f = Vector3.RotateTowards(low, finger, MaxBend * Mathf.Deg2Rad, 0); want = Quaternion.FromToRotation(finger, f) * want; finger = f; }
            Quaternion sw = Quaternion.FromToRotation(low, finger); float t = Turn(Quaternion.Inverse(L) * Quaternion.Inverse(sw) * want, X0); twist[s] = t; bend[s] = Mathf.Min(g, MaxBend); Quaternion T(float k) => Quaternion.AngleAxis(t * k, X0);
            Set("deltoid" + S, Half(U * Quaternion.Inverse(C)) * C); Set("upperarm" + S, U); Set("uptwist" + S, U * T(0.16f)); Set("elbow" + S, Half(L * Quaternion.Inverse(U)) * U * T(0.30f)); Set("lowerarm" + S, L * T(0.42f)); Set("lowtwist" + S, L * T(0.72f)); Set("wrist" + S, Half(sw) * L * T(1)); Set("hand" + S, want);
        }

        /// <summary>Ankle to its place, knee towards the pole: feet on the pedals or on the ground. twist: this part of the turn between shin and foot is already in the shin, so that the trousers do not wring at the ankle.
        /// longer: thigh and shin are so many times as long as in the model (Salem on another extra sole), then knee and ankle are put on their places in every frame, also at 1; 0 = nobody touches them.</summary>
        public void Leg(int s, Vector3 ankle, Vector3 pole, Quaternion foot, float twist = 0, float longer = 0)
        {
            var g = legs[s]; Quaternion inv = Quaternion.Inverse(model.rotation); ankle = model.InverseTransformPoint(ankle); pole = inv * pole; foot = inv * foot; Vector3 a = g[1].at, k = g[3].at, f = g[4].at, hip = model.InverseTransformPoint(g[1].t.position); float grow = longer > 0 ? longer : 1, l1 = (k - a).magnitude * grow, l2 = (f - k).magnitude * grow; Quaternion P = D("pelvis"); Reach(hip, l1, l2, ankle, pole, out Vector3 up, out Vector3 low);
            Quaternion U = Quaternion.FromToRotation(P * (k - a).normalized, up) * P, L = Quaternion.FromToRotation(U * (f - k).normalized, low) * U; Vector3 shin = (f - k).normalized; Quaternion T = twist == 0 ? Quaternion.identity : Quaternion.AngleAxis(Turn(Quaternion.Inverse(L) * foot, shin) * twist, shin);
            Set(g[0], Half(U * Quaternion.Inverse(P)) * P); Set(g[1], U); Set(g[2], Half(L * Quaternion.Inverse(U)) * U * Half(T)); Set(g[3], L * T); Set(g[4], foot);
            if (longer > 0) { Vector3 knee = hip + up * l1; g[2].t.position = g[3].t.position = model.TransformPoint(knee); g[4].t.position = model.TransformPoint(knee + low * l2); }
        }
        /// <summary>How far the hip has to come down for this leg to reach the ankle (world space); negative = so much is still free. longer: as in Leg.</summary>
        public float Drop(int s, Vector3 ankle, float longer = 1) { var g = legs[s]; Vector3 h = g[1].t.position - ankle; float l = (((g[3].at - g[1].at).magnitude + (g[4].at - g[3].at).magnitude) * longer - 0.0025f) * model.lossyScale.y; return h.y - Mathf.Sqrt(Mathf.Max(0.01f, l * l - h.x * h.x - h.z * h.z)); }
        /// <summary>From the hip joint to the ankle in the rest pose, in the space of the model; and the size of the model in the world.</summary>
        public float Span(int s) => (legs[s][4].at - legs[s][1].at).magnitude; public float Size => model.lossyScale.y;
        /// <summary>The ankle: where it is now in the world, and where it is in the rest pose in the space of the model.</summary>
        public Vector3 Ankle(int s) => legs[s][4].t.position; public Vector3 AnkleAtRest(int s) => legs[s][4].at;
        public Vector3 Wrist(int s) => b["hand" + Side[s]].t.position;
    }
}
