using System.Collections.Generic;
using UnityEngine;

namespace PogoCat
{
    /// <summary>
    /// Salem / سالم (NPC_SALEM): greets the cat at the start of every level, welcomes it at the finish, waves while it flies the last jump and cheers. Purely visual, he has no collider.
    /// Blender clips move the body; code on top of them keeps both feet planted (Footing), turns the head and eyes to the cat, blinks and mixes the expressions. He follows the physics body, so every playable character works.
    /// Only his left shoe stands on an extra sole: each foot has a height of its own above the same ground. The prefab also works outside a level: drop it anywhere, in any size (the same along all axes), move it while the game runs, and give it a target.
    /// </summary>
    public class SalemNpc : MonoBehaviour
    {
        public const string Id = "NPC_SALEM";
        public enum Role { Start, Goal }
        public enum Act { Idle, Wave, WaveBig, Clap, ThumbsUp, Celebrate }

        [Header("Filled by the editor tool")] public AnimationClip[] clips; public Material bodyMaterial, headMaterial, eyesMaterial, shoeMaterial;
        [Header("Shoes (metres)")] [Tooltip("Thickness of the extra sole under the heel of his left shoe. 0.09 as drawn; can be changed while the game runs"), Range(LiftThinnest, LiftThickest)] public float liftDepth = LiftDrawn;
        [Tooltip("Height of the left ankle bone above the ground, with the extra sole as drawn")] public float contactLeft = 0.19341f; [Tooltip("Height of the right ankle bone above the ground")] public float contactRight = 0.11800f;
        [Header("Only outside a level: whom he greets")] public Transform target;

        public Role role { get; private set; } public Act act { get; private set; } public bool Celebrating { get; private set; } public float HeadYaw => yaw; public Transform Head => b["head"]; public Footing Feet => feet; public bool Light => light; public float Since => since; public bool Landing => land;
        public static SalemNpc AtGoal; public static float GazeSign = 1;

        Level level; Transform model; Animation anim; Footing feet; HumanLimbs limbs; readonly Dictionary<string, Transform> b = new Dictionary<string, Transform>(); readonly List<SkinnedMeshRenderer> faces = new List<SkinnedMeshRenderer>(); readonly List<int[]> shapeIds = new List<int[]>(); readonly List<Renderer> nearMesh = new List<Renderer>(); Renderer eyeMesh, farMesh; Material eyes; Vector3 home, faceAxis; float radius = 1.15f; Vector3 seat /* where the cat hops on his island, seen from his place */, put; float putYaw, size;      // where Stand left him: found anywhere else, somebody has moved him
        const int Blink = 0, Happy = 1, Smile = 2, Open = 3, BrowUp = 4, LiftThin = 5, LiftThick = 6, Count = 7; static readonly string[] Shapes = { "Blink", "Happy", "Smile", "Open", "BrowUp", "LiftThin", "LiftThick" }; readonly float[] face = new float[Count], want = new float[Count], shown = { -1, -1, -1, -1, -1, -1, -1 };
        float age, since, blink, nextBlink = 2.8f, yaw, pitch, yawV, pitchV, goalYaw, waitYaw, landYaw, near = 99, flight, roomFor, nextDart; int falls, clapAt; bool seen = true, fresh = true, light, last, land; Transform[] mine; Quaternion[] held; Vector3[] heldAt; Vector3 away; Vector2 dart, dartTo, own; Vector4 st = new Vector4(1, 1, 0, 0);
        static readonly int MainST = Shader.PropertyToID("_MainTex_ST");
        public const float GazeX = 0.020f, GazeY = 0.040f;                 // how far the iris moves in the texture; both eyes lie side by side in it
        const float SeeFar = 95, LightFrom = 48, LiftDrawn = 0.09f, LiftStep = 0.06f /* from the drawn sole to the shape LiftThin or LiftThick */, LiftThinnest = LiftDrawn - LiftStep, LiftThickest = LiftDrawn + LiftStep, AnkleRise = 0.8378f /* so much of a change under the heel arrives under the ankle */, Askew = 30 /* so far he may stand turned away from the cat while he waits; his head makes up for it */;

        public static SalemNpc Create(Level level, SalemSpot s)
        {
            var go = Instantiate(GameAssets.I.salemPrefab, s.position, Quaternion.Euler(0, s.yaw, 0), level.transform); go.name = "Salem " + s.role; var n = go.GetComponent<SalemNpc>(); n.level = level; n.role = s.role; n.radius = s.radius; n.Init(); return n;
        }
        void Start() { if (feet == null) Init(); }

        void Init()
        {
            home = transform.position; goalYaw = transform.eulerAngles.y; foreach (var t in GetComponentsInChildren<Transform>(true)) b[t.name] = t; model = transform.GetChild(0); eyes = new Material(eyesMaterial); SkinnedMeshRenderer head = null;
            foreach (var r in GetComponentsInChildren<Renderer>(true))
            {
                r.lightProbeUsage = UnityEngine.Rendering.LightProbeUsage.Off; r.reflectionProbeUsage = UnityEngine.Rendering.ReflectionProbeUsage.Off;
                switch (r.name) { case "Salem_Far": farMesh = r; break; /* keeps the materials of the prefab, which knows the order of its parts */ case "Salem_Eyes": eyeMesh = r; r.sharedMaterial = eyes; r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off; break; default: nearMesh.Add(r); r.sharedMaterial = Skin(r.name); if (r.name == "Salem_Head") head = (SkinnedMeshRenderer)r; break; }
                if (r is SkinnedMeshRenderer s && s.sharedMesh.blendShapeCount > 0) { var ids = new int[Count]; for (int k = 0; k < Count; k++) ids[k] = Shape(s.sharedMesh, Shapes[k]); faces.Add(s); shapeIds.Add(ids); }
            }
            // which way his face looks, in the space of the head bone: the clips turn the head themselves
            faceAxis = head.sharedMesh.bindposes[System.Array.IndexOf(head.bones, b["head"])].MultiplyVector(head.transform.InverseTransformDirection(transform.forward)).normalized;
            limbs = new HumanLimbs(model); feet = new Footing(transform, limbs); feet.Place(home, goalYaw); mine = System.Array.ConvertAll("chest neck head hip.L upperleg.L knee.L lowerleg.L foot.L hip.R upperleg.R knee.R lowerleg.R foot.R".Split(' '), n => b[n]); held = System.Array.ConvertAll(mine, t => t.localRotation); heldAt = System.Array.ConvertAll(mine, t => t.localPosition); put = home; putYaw = goalYaw; size = limbs.Size;
            anim = model.GetComponent<Animation>(); if (anim == null) anim = model.gameObject.AddComponent<Animation>();
            foreach (var c in clips) { string n = c.name.Substring(c.name.LastIndexOf('|') + 1); if (anim.GetClip(n) == null) anim.AddClip(c, n); anim[n].wrapMode = WrapMode.Loop; }
            anim.playAutomatically = false; anim.cullingType = AnimationCullingType.AlwaysAnimate; anim.Play("Idle"); anim["Idle"].time = role == Role.Goal ? 1.3f : 0; Mood(act); SetLight(false); if (level == null) return;
            if (role == Role.Goal) { Aim(); AtGoal = this; } level.GoalReached += OnGoal;
        }
        /// <summary>He waits half turned from the last platform but one, where the cat and the camera come from, to the landing; if that is not enough, two steps turn him further for the last jump, as far as two steps can. There he stays for the celebration.</summary>
        void Aim()
        {
            int n = level.path.Count; float From(Platform p) { Vector3 d = (p.motion != null ? p.motion.basePosition : p.transform.position) - home; return Mathf.Atan2(d.x, d.z) * Mathf.Rad2Deg; } float a = From(level.path[n - 2]), sweep = Mathf.DeltaAngle(a, From(level.path[n - 1])); waitYaw = a + Mathf.Clamp(sweep * 0.8f, -Askew, Askew); landYaw = waitYaw + Mathf.Clamp(Mathf.DeltaAngle(waitYaw, a + sweep * 0.8f), -59, 59);
        }
        void OnDestroy() { if (level != null) level.GoalReached -= OnGoal; if (eyes != null) Destroy(eyes); if (AtGoal == this) AtGoal = null; }
        void OnEnable() { if (feet != null) Wake(); }
        /// <summary>Switched on again or back in sight: the clip goes on, and he stands where he belongs at once, nobody saw him walk there.</summary>
        void Wake() { anim.Play(act.ToString()); anim[act.ToString()].time = 0; clapAt = Beat(); fresh = true; }
        /// <summary>Somebody else has moved, turned or resized him: he belongs there from now on, and his feet with him.</summary>
        void Moved()
        {
            Vector3 d = transform.position - put; float turn = Mathf.DeltaAngle(putYaw, transform.eulerAngles.y); if (d.sqrMagnitude < 1e-12f && Mathf.Abs(turn) < 0.001f && Mathf.Abs(limbs.Size - size) < 1e-4f) return;
            home += d; goalYaw += turn; put += d; putYaw += turn; size = limbs.Size; fresh = true; if (role == Role.Goal && level != null) Aim();
        }
        void OnValidate() => ShowLift();
        /// <summary>The shapes of the extra sole for the present thickness.</summary>
        public void ShowLift() { foreach (var s in GetComponentsInChildren<SkinnedMeshRenderer>(true)) if (s.sharedMesh != null) for (int k = LiftThin; k < Count; k++) { int i = Shape(s.sharedMesh, Shapes[k]); if (i >= 0) s.SetBlendShapeWeight(i, Lift(k) * 100); } }

        static int Shape(Mesh m, string n) { for (int i = 0; i < m.blendShapeCount; i++) if (m.GetBlendShapeName(i).EndsWith(n)) return i; return -1; }
        /// <summary>The thickness he really stands on: never outside what the shapes can show, whoever wrote liftDepth.</summary>
        public float Depth => Mathf.Clamp(liftDepth, LiftThinnest, LiftThickest); /// <summary>His sole is not the drawn one, and only the full model can show that.</summary>
        public bool OtherSole => Mathf.Abs(Depth - LiftDrawn) > 0.005f;
        float Lift(int shape) => Mathf.Clamp01((shape == LiftThin ? LiftDrawn - Depth : Depth - LiftDrawn) / LiftStep);
        /// <summary>Height of an ankle bone above the ground while the foot stands, 0 = left, 1 = right.</summary>
        public float Contact(int s) => (s == 0 ? contactLeft + Rise : contactRight) * transform.lossyScale.y; float Rise => (Depth - LiftDrawn) * AnkleRise;
        /// <summary>His left leg is so many times as long as drawn: it makes up for the other sole, so knees, hips and hands stay where they are. The same rule as in sal_build.py for the .blend.</summary>
        public float LeftLeg(HumanLimbs l) => 1 - Rise / l.Span(0);
        /// <summary>The material of one of his meshes.</summary>
        public Material Skin(string mesh) => mesh == "Salem_Body" ? bodyMaterial : mesh == "Salem_Head" ? headMaterial : mesh == "Salem_Eyes" ? eyesMaterial : shoeMaterial;

        void OnGoal(Platform p) { if (role == Role.Goal) { Celebrating = true; Do(Act.Celebrate, 0.14f); } }

        void Do(Act a, float fade = 0.28f)
        {
            if (act == a) return; act = a; since = 0; var s = anim[a.ToString()]; if (!s.enabled || s.weight < 0.01f) s.time = 0; anim.CrossFade(a.ToString(), fade); clapAt = Beat(); Mood(a);
        }
        void Mood(Act a)
        {
            void F(float happy, float smile, float open, float brow) { want[Happy] = happy; want[Smile] = smile; want[Open] = open; want[BrowUp] = brow; }
            // as drawn: a closed smile while he greets, eyes shut with joy and the mouth open when he celebrates
            switch (a) { case Act.Wave: F(0, 1, 0, 0.15f); break; case Act.WaveBig: F(0, 1, 0, 0.25f); break; case Act.Clap: F(1, 0.4f, 0.75f, 0.2f); break; case Act.ThumbsUp: F(1, 0.5f, 0.85f, 0.2f); break; case Act.Celebrate: F(1, 0, 1, 0); break; default: F(0, 0.45f, 0, 0); break; }
        }
        /// <summary>The hands meet twice in the clip, at a quarter and at three quarters.</summary>
        int Beat() { var s = anim["Clap"]; return (int)(s.time / s.length * 2 + 0.5f); }

        Transform Cat => target != null ? target : level != null && level.pogo != null ? level.pogo.transform : null;
        /// <summary>Is the cat in the air on its way to this platform? Its landing place is often only sure at the very end, because it is steered in the air: until then it counts if it would come down beyond the edge of the platform before, on the way to this one, flying on as it does now.</summary>
        bool FliesTo(int i)
        {
            if (level.Progress >= i || flight < 0.1f) return false; var p = level.path[i]; Vector3 goal = p.transform.position, d = level.pogo.LandingPoint - goal;
            if (level.pogo.HasLanding && Mathf.Abs(d.y) < 0.8f && new Vector2(d.x, d.z).magnitude < Mathf.Max(p.size.x, p.size.z) * 0.5f + 0.3f) return true; if (near < radius + 0.1f) return false;          // it hops about on his island
            var left = level.path[i - 1]; Vector3 from = left.transform.position, way = goal - from, at = level.pogo.Body.position, v = level.pogo.Body.linearVelocity; float g = -Physics.gravity.y, q = v.y * v.y + 2 * g * (at.y - goal.y); if (q < 0) return false;
            Vector3 l = at + v * ((v.y + Mathf.Sqrt(q)) / g) - from; way.y = l.y = 0; float k = Vector3.Dot(l, way) / Mathf.Max(way.sqrMagnitude, 0.01f); return k * way.magnitude > Mathf.Max(left.size.x, left.size.z) * 0.5f + 0.4f && k < 1.5f && (l - way * k).magnitude < 2.4f;
        }

        /// <summary>How far he would have to turn from where his feet belong now.</summary>
        float Off(float way) => Mathf.Abs(Mathf.DeltaAngle(goalYaw, way));

        void Update()
        {
            float dt = Time.deltaTime; var cat = Cat; if (dt <= 0 || cat == null) return; Moved(); age += dt; since += dt; Vector3 d = cat.position - home; near = new Vector2(d.x, d.z).magnitude; flight = level == null || level.pogo.InStance ? 0 : flight + dt;
            if (role == Role.Start || level == null) StartScript(); else GoalScript();
            // far behind in the fog: nothing to draw or animate. Middle distance: the light mesh, which only has the drawn sole
            var c = Camera.main; float dist = c == null ? 0 : (c.transform.position - home).magnitude; bool vis = dist < SeeFar; if (vis != seen) { seen = vis; anim.enabled = vis; if (vis) { Wake(); anim.Sample(); } SetLight(light); } if (light ? dist < LightFrom - 1 || OtherSole : dist > LightFrom + 1 && !OtherSole) SetLight(!light);
            if (act == Act.Clap) { int beat = Beat(); if (beat != clapAt) { clapAt = beat; GameEvents.RaiseSound("clap", home); } }
        }
        /// <summary>The light head has only the plain face, so the eyes in it are plain as well: nobody must stay in the middle of a blink.</summary>
        void SetLight(bool on) { light = on; foreach (var r in nearMesh) r.enabled = seen && !on; farMesh.enabled = seen && on; eyeMesh.enabled = seen; if (on) for (int i = 0; i < LiftThin; i++) Write(i, 0); }
        /// <summary>His eyes are open or closed, as he is drawn: half way between the two, iris and skin would lie inside each other. Brows, cheeks and mouth still move smoothly.</summary>
        void Lids() { bool joy = face[Happy] >= 0.5f, shut = !joy && face[Blink] >= 0.5f; for (int k = 0; k < faces.Count; k++) if (faces[k] == eyeMesh) { faces[k].SetBlendShapeWeight(shapeIds[k][Happy], joy ? 100 : 0); faces[k].SetBlendShapeWeight(shapeIds[k][Blink], shut ? 100 : 0); } }
        void Write(int i, float w) { shown[i] = w; for (int k = 0; k < faces.Count; k++) if (shapeIds[k][i] >= 0) faces[k].SetBlendShapeWeight(shapeIds[k][i], w * 100); }

        void StartScript()
        {
            if (level != null && level.Falls != falls && !level.Falling) { falls = level.Falls; if (level.CheckpointIndex == 0 && near < 14) { Do(Act.ThumbsUp); return; } }
            int there = level != null ? level.Progress : 0; switch (act)
            {
                case Act.Idle: if (age < 6 ? age > 0.35f : near < 9 && since > 9 && there <= 1) Do(Act.Wave); break;
                case Act.Wave: if (since > (age < 12 ? 7 : 4) && (near < 12 || level == null) || there > 3) Do(Act.Idle, 0.45f); break;
                case Act.ThumbsUp: if (since > 3.6f) Do(Act.Idle, 0.45f); break;
            }
        }

        void GoalScript()
        {
            if (Celebrating)
            {
                if (act == Act.Celebrate && since > 2.95f) Do(Act.Clap, 0.2f); else if (act == Act.Clap && since > 2.4f) Do(Act.ThumbsUp, 0.25f); else if (act == Act.ThumbsUp && since > 4.0f) Do(Act.Clap, 0.25f); return;
            }
            int n = level.path.Count; bool close = near < 14 || level.Progress >= n - 3, before = last; last = level.Progress >= n - 2 || FliesTo(n - 2); land = FliesTo(n - 1) || land && flight > 0 && !level.Falling;
            if (last && !before) { Do(Act.WaveBig); since = 0; }                                             // it comes to the platform before the last: a big welcome
            switch (act)
            {
                case Act.Idle: if (close && since > 0.2f) Do(Act.WaveBig); break;
                case Act.WaveBig: if (!close && near > 18) Do(Act.Idle, 0.4f); else if (since > 6.6f && !land) Do(Act.Clap, 0.36f); break;       // keeps cheering while the cat lines up the last jumps
                case Act.Clap: if (since > 2.4f || land) Do(close ? Act.WaveBig : Act.Idle); break;                                          // he claps with his eyes shut: for the last jump he waves instead, turns with it and watches it until it lands
            }
        }

        /// <summary>Where he goes to get out of the cat's way, both seen from his place: straight away from it, but never over the edge. If that is too close he goes on round the edge, only as far as he has to and never through the cat: the place stays ahead of him until he is there.</summary>
        Vector3 Aside(Vector3 it, float edge, float room)
        {
            Vector3 g = transform.position - home - it; g.y = 0; Vector3 to = Vector3.ClampMagnitude(it + (g.sqrMagnitude > 0.001f ? g.normalized : transform.right) * 0.95f, edge); float m = it.magnitude; if ((to - it).magnitude >= room) return to;
            float a = Vector3.SignedAngle(to, -it, Vector3.up), arc = Mathf.Acos(Mathf.Clamp((room * room - edge * edge - m * m) / (2 * edge * m), -1, 1)) * Mathf.Rad2Deg - 2;       // so far to both sides of the place opposite the cat there is room enough
            return Quaternion.AngleAxis(Mathf.Sign(a) * Mathf.Clamp(Mathf.Abs(a) - arc, 0, 60), Vector3.up) * to;
        }

        void LateUpdate()
        {
            float dt = Mathf.Min(Time.deltaTime, 0.05f); var cat = Cat; if (!seen || cat == null) return; if (dt <= 0) { for (int i = 0; i < mine.Length; i++) { mine[i].localPosition = heldAt[i]; mine[i].localRotation = held[i]; } return; } /* the game is paused: whatever the clip writes, he keeps his pose */ Moved(); Vector3 look = cat.position + Vector3.up * 0.95f; var cam = Camera.main;
            if (Celebrating && cam != null) look = act == Act.ThumbsUp ? cam.transform.position : Vector3.Lerp(look, cam.transform.position, act == Act.Celebrate ? 0.45f * Mathf.SmoothStep(0, 1, since - 0.7f) : 0.45f);      // right after the landing the camera is still swinging round: first he only looks at the cat

            // ---- leaves room if the cat hops onto his island, and comes back when it has gone ----
            Vector3 c = (flight > 0.2f && level.pogo.HasLanding ? level.pogo.LandingPoint : cat.position) - home; bool beside = Mathf.Abs(c.y) < 1.8f; c.y = 0; if ((c - seat).sqrMagnitude > 0.012f) seat = c;       // it hops on one spot, but never quite the same: no reason to walk about
            float edge = radius - 0.50f, m = seat.magnitude, room = Mathf.Min(0.80f, edge + m - 0.03f);          // what he would like to have, and what there is at most with the cat near the middle
            if (beside && (away - seat).magnitude < (away.sqrMagnitude < 0.01f ? room : room - 0.10f)) { away = Aside(seat, edge, room); roomFor = 1.0f; } else if (m > 1.25f && (roomFor -= dt) < 0) away = Vector3.zero;

            // ---- both feet stay planted. Once the head can no longer follow, they walk round with small steps; the hips turn a little by themselves ----
            Vector3 flat = (Celebrating ? cat.position : look) - transform.position; float to = Mathf.Atan2(flat.x, flat.z) * Mathf.Rad2Deg, way = to, most = Celebrating ? 62 : 48;
            if (role == Role.Goal && !Celebrating && level != null) { if (land) way = landYaw; else if (last || Mathf.Abs(Mathf.DeltaAngle(waitYaw, to)) < (Off(waitYaw) < 15 ? 48 : 24)) way = waitYaw; if (way != to) most = 14; }
            if (Off(way) > (feet.Walking && !Celebrating ? 12 : most)) goalYaw = way; if (fresh) { fresh = false; feet.Place(home + away, goalYaw); }
            float free = Celebrating ? 20 : 10; feet.Stand(dt, home + away, goalYaw, Mathf.Clamp(Mathf.DeltaAngle(goalYaw, to) * (Celebrating ? 0.65f : 0.22f), -free, free), Contact(0), Contact(1), LeftLeg(limbs)); put = transform.position; putYaw = transform.eulerAngles.y;

            // ---- head follows the cat on top of what the clip does with it, the eyes get there first ----
            var head = b["head"]; Vector3 l = transform.InverseTransformDirection(look - head.position - Vector3.up * (0.22f * size)), f = transform.InverseTransformDirection(Gaze); float ry = Mathf.Atan2(l.x, l.z) * Mathf.Rad2Deg, ty = Mathf.Clamp(ry, -64, 64), tp = Mathf.Clamp(-Mathf.Atan2(l.y, new Vector2(l.x, l.z).magnitude) * Mathf.Rad2Deg, -36, 26);
            own = Vector2.Lerp(own, new Vector2(Mathf.Atan2(f.x, f.z), -Mathf.Asin(Mathf.Clamp(f.y, -1, 1))) * Mathf.Rad2Deg, 1 - Mathf.Exp(-dt * 3));       // the slow part of the clip's own turn is taken out, his nods stay
            yaw = Mathf.SmoothDamp(yaw, ty, ref yawV, 0.17f, 400, dt); pitch = Mathf.SmoothDamp(pitch, tp, ref pitchV, 0.19f, 300, dt); float dy = yaw - own.x, dp = pitch - own.y, chest = 0.12f; Vector3 up = transform.up, right = transform.right;
            Turn(b["chest"], up, dy * chest); Turn(b["neck"], up, dy * (0.42f - chest)); Turn(b["neck"], right, dp * 0.35f); Turn(head, up, dy * 0.58f); Turn(head, right, dp * 0.65f); for (int i = 0; i < mine.Length; i++) { held[i] = mine[i].localRotation; heldAt[i] = mine[i].localPosition; } if (light) return;
            nextDart -= dt; if (nextDart < 0) { nextDart = Random.Range(0.7f, 2.4f); dartTo = near < 9 ? Vector2.zero : new Vector2(Random.Range(-0.35f, 0.35f), Random.Range(-0.2f, 0.2f)); } dart = Vector2.MoveTowards(dart, dartTo, dt * 5);
            // the model's left is -X seen from the front, so a look towards +yaw slides the iris towards -U
            float gx = Mathf.Clamp((ry - yaw) / 26 + ty / 160 + dart.x, -1, 1), g2 = Mathf.Clamp((pitch - tp) / 24 - tp / 130 + dart.y, -1, 1); st.z = Mathf.Lerp(st.z, GazeSign * gx * GazeX, dt * 22); st.w = Mathf.Lerp(st.w, -g2 * GazeY, dt * 22); eyes.SetVector(MainST, st);

            // ---- face, and the thickness of the extra sole ----
            nextBlink -= dt; if (nextBlink < 0) { nextBlink = Random.value < 0.18f ? 0.28f : Random.Range(1.8f, 4.6f); blink = 0.17f; } blink = Mathf.Max(0, blink - dt);
            for (int i = Happy; i <= BrowUp; i++) face[i] = Mathf.MoveTowards(face[i], i == Smile && act == Act.Idle && near < 6 ? 1 : want[i], dt * (i == Happy ? 7 : 5));
            face[Blink] = (blink > 0 ? Mathf.Clamp01(1.35f * (1 - Mathf.Abs(blink - 0.085f) / 0.085f)) : 0) * (1 - face[Happy]); face[LiftThin] = Lift(LiftThin); face[LiftThick] = Lift(LiftThick);
            for (int i = 0; i < Count; i++) if (shown[i] != 0 || face[i] != 0) Write(i, face[i]); Lids();                  // a clip may reset the shapes in every frame: keep writing whatever is not neutral
        }
        /// <summary>Weight (0..1) the renderers really hold (the lowest when several meshes share the shape), for the tests.</summary>
        public float Shown(string shape) { int i = System.Array.IndexOf(Shapes, shape); float w = 1; bool any = false; for (int k = 0; k < faces.Count; k++) if (shapeIds[k][i] >= 0) { any = true; w = Mathf.Min(w, faces[k].GetBlendShapeWeight(shapeIds[k][i]) / 100); } return any ? w : 0; }
        /// <summary>Direction his face looks in the world, one of his bones, an ankle (0 = left, 1 = right).</summary>
        public Vector3 Gaze => b["head"].rotation * faceAxis; public Transform Part(string n) => b[n]; public Vector3 Ankle(int s) => limbs.Ankle(s);
        static void Turn(Transform t, Vector3 axis, float deg) { t.rotation = Quaternion.AngleAxis(deg, axis) * t.rotation; }
    }
}
