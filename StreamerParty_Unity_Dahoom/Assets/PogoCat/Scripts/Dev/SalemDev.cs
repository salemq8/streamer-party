using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace PogoCat
{
    /// <summary>What the test of Salem (-npc) watches in every single frame, and his pictures from all sides.</summary>
    public static partial class DevTools
    {
        /// <summary>
        /// Follows one Salem through the level: a foot that stands stays on its place and at its own height above the ground, one foot always stands, he steps round when he turns, waves, thumb and fist look as drawn, he never bends down,
        /// he never comes between the camera and the last landing, and the light mesh takes over far away. Reads the bones after they were posed for the frame before.
        /// </summary>
        class SalemWatch
        {
            class Act { public int frames; public float slide, height; }
            public bool Skip; public float Turned, KnownFor, WaveFor, Ahead, Hides, Low = 9; /* of the last jump: how long the landing place on his island was known, and how long he had been waving with open eyes when it came down; and how low his head ever was */ public float Swing => right - left; public int StepsInTheJump; public string Where = "";
            public float WaveLow = 9, FistLow = 9, ThumbLow = 9;                                                                         // worst values while he waves, celebrates and holds the thumb up
            readonly SalemNpc s; readonly GameRoot g; readonly Level level; readonly float ground; readonly Renderer[] near; readonly Renderer far, eyes; readonly Dictionary<SalemNpc.Act, Act> acts = new Dictionary<SalemNpc.Act, Act>();
            readonly Vector3[] at = new Vector3[2]; readonly bool[] stood = new bool[2]; float yaw0 = 999, left = 9, right = -9, lift, air; int seen, wrong, floats, farFrames, steps0 = -1;

            public SalemWatch(GameRoot g, SalemNpc s) { this.g = g; this.s = s; level = g.level; ground = level.salemSpots.First(x => x.role == s.role).position.y; var all = s.GetComponentsInChildren<Renderer>(true); far = all.First(r => r.name == "Salem_Far"); eyes = all.First(r => r.name == "Salem_Eyes"); near = all.Where(r => r != far && r != eyes).ToArray(); }

            public IEnumerator Run() { while (s != null) { yield return null; if (s != null) Frame(); } }

            void Frame()
            {
                // the right meshes for the distance; near the two limits either is fine. The light mesh has the drawn sole only
                float dist = (g.cam.transform.position - s.transform.position).magnitude; bool any = near.Any(r => r.enabled) || far.enabled, full = !far.enabled && eyes.enabled && near.All(r => r.enabled), light = far.enabled && eyes.enabled && near.All(r => !r.enabled); if (!any || Skip || !s.isActiveAndEnabled || Time.deltaTime <= 0) seen = 0; else seen++;
                if (s.isActiveAndEnabled && !Skip && level.RunTime > 0.2f && (dist > 100 && any || dist > 53 && dist < 92 && !(s.OtherSole ? full : light) || dist < 43 && !full)) wrong++; if (far.enabled && s.isActiveAndEnabled) farFrames++;
                if (seen < 3) { stood[0] = stood[1] = false; return; }
                if (!acts.TryGetValue(s.act, out var a)) acts[s.act] = a = new Act(); a.frames++; int up = 0;
                for (int i = 0; i < 2; i++)
                {
                    Vector3 p = s.Ankle(i); float h = p.y - ground - s.Contact(i); lift = Mathf.Max(lift, h); if (h > 0.003f) up++;
                    if (s.Feet.Step == i) { stood[i] = false; if (h < -0.003f) floats++; continue; }
                    if (!stood[i]) { stood[i] = true; at[i] = p; } Vector3 d = p - at[i]; d.y = 0; float slide = d.magnitude; /* however long he stands there */ if (slide > 0.003f || Mathf.Abs(h) > 0.003f) if (Where == "") Where = $"first at {level.RunTime:F1} s in {s.act}, foot {i}"; a.slide = Mathf.Max(a.slide, slide); a.height = Mathf.Max(a.height, Mathf.Abs(h));
                }
                if (up > 1) floats++; float yaw = s.transform.eulerAngles.y; if (yaw0 > 900) yaw0 = yaw; Turned = Mathf.Max(Turned, Mathf.Abs(Mathf.DeltaAngle(yaw0, yaw)));

                Vector3 Own(string n) => s.transform.InverseTransformPoint(s.Part(n).position); float head = Own("head").y; Low = Mathf.Min(Low, head);
                if (s.Since > 0.5f && s.act == SalemNpc.Act.Wave) { float x = Own("middle1.R").x; left = Mathf.Min(left, x); right = Mathf.Max(right, x); WaveLow = Mathf.Min(WaveLow, Own("hand.R").y - head); }
                if (s.Since > 0.5f && s.act == SalemNpc.Act.Celebrate) FistLow = Mathf.Min(FistLow, Own("middle1.R").y - head); if (s.Since > 0.5f && s.act == SalemNpc.Act.Celebrate || s.role == SalemNpc.Role.Goal && s.Since > 0.5f && s.act == SalemNpc.Act.ThumbsUp) ThumbLow = Mathf.Min(ThumbLow, (s.Part("thumb2.L").position - s.Part("thumb1.L").position).normalized.y);
                if (s.Celebrating && Arg("-trace", "") != "") { float Way(Vector3 p) { Vector3 w = p - s.transform.position; return Mathf.DeltaAngle(yaw, Mathf.Atan2(w.x, w.z) * Mathf.Rad2Deg); } Debug.Log($"PARTY L{level.def.number} {s.act} {s.Since:F2} camera {Way(g.cam.transform.position):F0}, cat {Way(g.pogo.transform.position):F0} at {(g.pogo.transform.position - s.transform.position).magnitude:F1} m, goal {Way(level.path[level.path.Count - 1].transform.position):F0}, before {Way(level.path[level.path.Count - 2].transform.position):F0}, steps {s.Feet.Steps}, island {s.transform.position - level.salemSpots.First(x => x.role == s.role).position}"); }
                // the last jump: free sight from the camera to the cat and to the place where it comes down
                bool jump = s.role == SalemNpc.Role.Goal && g.state == GameRoot.State.Playing && level.Progress == level.path.Count - 2 && !g.pogo.InStance; if (!jump) { steps0 = -1; return; } if (steps0 < 0) { steps0 = s.Feet.Steps; KnownFor = WaveFor = Ahead = air = 0; } StepsInTheJump = s.Feet.Steps - steps0; air += Time.deltaTime;
                var last = level.path[level.path.Count - 1]; Vector3 to = g.pogo.LandingPoint - last.transform.position; if (air > 0.1f && g.pogo.HasLanding && Mathf.Abs(to.y) < 0.8f && new Vector2(to.x, to.z).magnitude < Mathf.Max(last.size.x, last.size.z) * 0.5f + 0.3f) { KnownFor += Time.deltaTime; WaveFor = s.act == SalemNpc.Act.WaveBig && s.Shown("Happy") < 0.5f ? WaveFor + Time.deltaTime : 0; }
                if (s.Landing) Ahead += Time.deltaTime; if (Arg("-trace", "") != "") { Vector3 v = g.pogo.Body.linearVelocity, at = g.pogo.Body.position, from = level.path[level.path.Count - 2].transform.position, way = last.transform.position - from, o = at - from; way.y = o.y = 0; Debug.Log($"TRACE L{level.def.number} air {air:F2} y {at.y - last.transform.position.y:F1} vy {v.y:F1} way {Vector3.Dot(o, way) / way.sqrMagnitude:F2} speed {Vector3.Dot(v, way.normalized):F1} of {way.magnitude:F1} m, expects him {s.Landing}, {s.act}, yaw {Mathf.DeltaAngle(s.transform.eulerAngles.y, Mathf.Atan2(to.x, to.z) * Mathf.Rad2Deg):F0}"); }
                Vector3 eye = g.cam.transform.position; foreach (Vector3 aim in new[] { g.pogo.transform.position + Vector3.up * 0.8f, g.pogo.LandingPoint + Vector3.up * 0.3f }) if (new[] { "head", "chest", "pelvis", "hand.L", "hand.R", "foot.L", "foot.R" }.Any(n => { Vector3 p = s.Part(n).position, w = aim - eye; float u = Mathf.Clamp01(Vector3.Dot(p - eye, w) / w.sqrMagnitude); return u < 0.97f && (eye + w * u - p).magnitude < (n == "head" ? 0.42f : 0.30f); })) { Hides += Time.deltaTime; break; }
            }

            public IEnumerable<SalemNpc.Act> Seen => acts.Where(x => x.Value.frames > 5).Select(x => x.Key);
            public void Report(string who, Action<string, bool, string> check)
            {
                check($"{who}: feet planted in every movement", acts.Count > 0 && acts.Values.All(a => a.slide < 0.003f && a.height < 0.003f) && floats == 0, string.Join(", ", acts.Select(a => $"{a.Key.ToString()} slid {a.Value.slide * 1000:F1} mm, height {a.Value.height * 1000:F1} mm off ({a.Value.frames})")) + $"; frames with both feet up or one under the ground {floats}, highest step {lift * 100:F1} cm {Where}");
                check($"{who}: light mesh far away, nothing in the fog", wrong == 0, $"{farFrames} frames with the light mesh, wrong in {wrong}");
            }
        }

        /// <summary>The cat hops onto his island, near the middle and near the edge: he makes room, then he stands still for as long as it hops there, and he goes home once it has left.</summary>
        static IEnumerator SalemVisit(GameRoot g, SalemNpc s, Action<string, bool, string> check, Action<string> grab)
        {
            Vector3 home = g.level.salemSpots.First(x => x.role == s.role).position, start = g.pogo.transform.position; int most = 0; float near = 9, far = 0; string note = ""; Vector3 Flat(Vector3 v) { v.y = 0; return v; }
            foreach (var at in new[] { new Vector2(0.1f, 200), new Vector2(0.25f, 60), new Vector2(0.6f, 310) })
            {
                g.pogo.Teleport(home + Quaternion.Euler(0, at.y, 0) * Vector3.forward * at.x + Vector3.up * 0.75f, g.pogo.transform.eulerAngles.y); int steps = -1, before = s.Feet.Steps; float t = 0;
                while (t < 5) { yield return null; t += Time.deltaTime; far = Mathf.Max(far, Flat(s.transform.position - home).magnitude); if (t < 2.5f) continue; if (steps < 0) steps = s.Feet.Steps; near = Mathf.Min(near, Flat(g.pogo.transform.position - s.transform.position).magnitude); }
                most = Mathf.Max(most, s.Feet.Steps - steps); note += $" {at.x:F2} m: {steps - before} steps, then {s.Feet.Steps - steps};"; grab($"visit_{at.x * 100:F0}");
            }
            g.pogo.Teleport(start + Vector3.up * 0.5f, g.pogo.transform.eulerAngles.y); for (float t = 0; t < 4; t += Time.deltaTime) yield return null; float back = Flat(s.transform.position - home).magnitude;
            check("makes room for the cat on his island, then stands still", most == 0 && near > 0.5f && far < 0.8f, $"cat this far from the middle:{note} never closer than {near:F2} m, never further than {far:F2} m from the middle"); check("goes home when the cat has left", back < 0.06f && g.level.Falls == 0, $"{back * 100:F1} cm off, falls {g.level.Falls}");
        }

        /// <summary>He from four sides as the light mesh, and how far its colours are from those of the full figure (0..1, mean over the pixels he covers): a part with the wrong material shows at once.</summary>
        static float SalemFar(GameRoot g, RenderTexture rt, SalemNpc s, out Texture2D light)
        {
            var all = s.GetComponentsInChildren<Renderer>(true); var was = all.Select(r => r.enabled).ToArray(); void Show(Func<string, bool> on) { foreach (var r in all) r.enabled = on(r.name); }
            Show(n => n != "Salem_Far"); var full = SalemRound(g, rt, s, false); Show(n => n == "Salem_Far" || n == "Salem_Eyes"); light = SalemRound(g, rt, s, false); Show(n => false); var none = SalemRound(g, rt, s, false); for (int i = 0; i < all.Length; i++) all[i].enabled = was[i];
            var a = full.GetPixels32(); var b = light.GetPixels32(); var c = none.GetPixels32(); int D(Color32 x, Color32 y) => Mathf.Abs(x.r - y.r) + Mathf.Abs(x.g - y.g) + Mathf.Abs(x.b - y.b); double sum = 0; int n0 = 0; for (int i = 0; i < a.Length; i++) if (D(a[i], c[i]) > 24 || D(b[i], c[i]) > 24) { n0++; sum += D(a[i], b[i]); } UnityEngine.Object.Destroy(full); UnityEngine.Object.Destroy(none); return n0 == 0 ? 1 : (float)(sum / n0 / 765);
        }
        /// <summary>Him from the front, his right, the back and his left in one picture (or the same of his shoes), in the light of the level. No frame passes, so he does not look round to the camera; whatever stands between it and him (the cat, flowers) is cut away.</summary>
        static Texture2D SalemRound(GameRoot g, RenderTexture rt, SalemNpc s, bool shoes)
        {
            var t = g.cam.transform; var cam = g.cam.cam; Vector3 p0 = t.position; var q0 = t.rotation; float f0 = cam.fieldOfView, n0 = cam.nearClipPlane, dist = shoes ? 2.2f : 5.2f; cam.nearClipPlane = dist - (shoes ? 0.6f : 0.8f); var canvas = g.ui.GetComponentsInChildren<Canvas>().Where(x => x.enabled).ToArray(); foreach (var cv in canvas) cv.enabled = false;
            int w = shoes ? rt.width / 2 : rt.width * 2 / 5, h = shoes ? rt.height / 2 : rt.height; var sheet = new Texture2D(shoes ? w * 2 : w * 4, shoes ? h * 2 : h, TextureFormat.RGB24, false); Vector3 a = s.Ankle(0), b = s.Ankle(1), at = shoes ? new Vector3((a.x + b.x) * 0.5f, Mathf.Min(a.y - s.Contact(0), b.y - s.Contact(1)) + 0.13f, (a.z + b.z) * 0.5f) : s.transform.position + Vector3.up * 0.92f; float yaw = s.transform.eulerAngles.y;
            for (int i = 0; i < 4; i++)
            {
                Vector3 way = (Quaternion.Euler(0, yaw + i * 90, 0) * Vector3.forward + Vector3.up * (shoes ? 0.20f : 0.10f)).normalized; t.position = at + way * dist; t.LookAt(at); cam.fieldOfView = shoes ? 32 : 24;                    // the shoes fill the middle quarter of the picture
                Canvas.ForceUpdateCanvases(); cam.Render(); var o = RenderTexture.active; RenderTexture.active = rt; sheet.ReadPixels(new Rect((rt.width - w) / 2, (rt.height - h) / 2, w, h), shoes ? i % 2 * w : i * w, shoes ? (1 - i / 2) * h : 0); RenderTexture.active = o;
            }
            foreach (var cv in canvas) cv.enabled = true; t.SetPositionAndRotation(p0, q0); cam.fieldOfView = f0; cam.nearClipPlane = n0; return sheet;
        }

        /// <summary>The thickness of the extra sole while the game runs: the shoe changes, the ankle follows, the right foot, the hips and both knees stay as they were in the frame before; and he stands at once when he is switched off and on.</summary>
        static IEnumerator SalemShoes(GameRoot g, RenderTexture rt, SalemNpc s, SalemWatch w, Action<string, bool, string> check, Action<string, Texture2D> save, string file)
        {
            w.Skip = true; float ground = g.level.salemSpots.First(x => x.role == s.role).position.y, drawn = s.liftDepth, right = s.Ankle(1).y; string note = ""; bool ok = true; float Knee(string S, int i) { Vector3 k = s.Part("knee" + S).position; return Vector3.Angle(k - s.Part("upperleg" + S).position, s.Ankle(i) - k); }
            foreach (var (depth, shape) in new[] { (0.15f, "LiftThick"), (0.03f, "LiftThin"), (0.09f, "") })
            {
                float hips = s.Part("pelvis").position.y, kl = Knee(".L", 0), kr = Knee(".R", 1); s.liftDepth = depth; yield return null; hips = s.Part("pelvis").position.y - hips; kl = Knee(".L", 0) - kl; kr = Knee(".R", 1) - kr; yield return new WaitForSeconds(0.4f);
                float l = s.Ankle(0).y - ground - s.contactLeft - (depth - 0.09f) * 0.8378f, r = s.Ankle(1).y - right; bool fits = Mathf.Abs(l) < 0.003f && Mathf.Abs(r) < 0.003f && (shape == "" ? s.Shown("LiftThick") + s.Shown("LiftThin") < 0.01f : s.Shown(shape) > 0.99f) && Mathf.Abs(hips) < 0.004f && Mathf.Abs(kl) < 4 && Mathf.Abs(kr) < 2; ok &= fits; note += $"{depth * 100:F0} cm: left {l * 1000:F1} mm, right {r * 1000:F1} mm off, hips {hips * 1000:F1} mm, knees {kl:F1} and {kr:F1} deg{(fits ? "" : " WRONG")}; "; if (shape != "") save(file + shape, SalemRound(g, rt, s, true));
            }
            s.liftDepth = drawn; check("extra sole from 3 to 15 cm", ok, note); s.gameObject.SetActive(false); yield return new WaitForSeconds(0.3f); s.gameObject.SetActive(true); yield return null; yield return null; float off = Mathf.Max(Mathf.Abs(s.Ankle(0).y - ground - s.Contact(0)), Mathf.Abs(s.Ankle(1).y - ground - s.Contact(1))); check("switched off and on: stands at once", off < 0.003f && !s.Feet.Walking, $"{off * 1000:F1} mm off"); w.Skip = false;
        }
    }
}
