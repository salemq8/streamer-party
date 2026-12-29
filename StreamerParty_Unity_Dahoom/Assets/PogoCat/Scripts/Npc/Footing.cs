using UnityEngine;

namespace PogoCat
{
    /// <summary>
    /// Somebody who stands on two planted feet. The clip poses the body; then Stand() sets the body between the feet and puts each ankle back on its own place on the ground, so nothing slides.
    /// When he belongs somewhere else (he turns, he makes room) the feet walk there: small steps, never both feet at once, until both are home again.
    /// Places are in world space, angles are degrees round the vertical axis, foot 0 = left, 1 = right. All lengths below are those of the unscaled figure: a larger one stands wider and takes longer steps.
    /// </summary>
    public class Footing
    {
        public const float StepTime = 0.24f, Lift = 0.045f;                                              // one step, and how high the foot goes on its arc
        const float FarMove = 0.05f, FarTurn = 14, NearMove = 0.012f, NearTurn = 3.5f, Rest = 0.03f;     // a foot further off than Far starts the walk, closer than Near is home; Rest: both feet stand between two steps
        const float Open = 60, Shut = 24, Stride = 0.24f, Narrow = 0.20f, Ahead = 32;                    // one foot against the other: toes apart, toes together, longest step, closest beside each other; and how far the hips may turn ahead of a foot

        readonly Transform body; readonly HumanLimbs limbs; readonly Vector3[] rest = new Vector3[2], home = new Vector3[2], at = new Vector3[2]; readonly float[] yaw = new float[2], up = new float[2];
        Vector3 from, to, middle, middleV; float fromYaw, toYaw, u, wait, yawV, sunk, size = 1; int last = -1; bool lastStep;

        /// <summary>Where the body faces.</summary>
        public float Yaw { get; private set; } /// <summary>The foot in the air, -1 = both stand.</summary>
        public int Step { get; private set; } = -1; public bool Walking { get; private set; } /// <summary>Both feet are home, or the last one is on its way.</summary>
        public bool Settled => !Walking || lastStep; public int Steps { get; private set; }

        public Footing(Transform body, HumanLimbs limbs) { this.body = body; this.limbs = limbs; for (int s = 0; s < 2; s++) { rest[s] = limbs.AnkleAtRest(s); rest[s].y = 0; } Measure(); }
        void Measure() { size = limbs.Size; for (int s = 0; s < 2; s++) home[s] = rest[s] * size; }

        static Quaternion Flat(float yaw) => Quaternion.Euler(0, yaw, 0);
        static float Side(int s) => s == 0 ? -1 : 1;
        /// <summary>Nothing while there is room, then a soft start.</summary>
        float Soft(float x) { float e = 0.006f * size; return x > e ? x : x < -e ? 0 : (x + e) * (x + e) / (4 * e); }

        /// <summary>Both feet home at once: at the beginning, or while nobody sees him.</summary>
        public void Place(Vector3 goal, float goalYaw)
        {
            Measure(); for (int s = 0; s < 2; s++) { at[s] = goal + Flat(goalYaw) * home[s]; yaw[s] = goalYaw; up[s] = 0; }
            Step = -1; Walking = false; wait = 0; Yaw = goalYaw; yawV = sunk = 0; middle = goal; middleV = Vector3.zero;
        }

        /// <summary>Runs after the clip. goal, goalYaw: where he belongs. twist: the hips turn so far away from that, on planted feet. left, right: height of the ankles above the ground. leftLeg: that leg is so many times as long as in the model.</summary>
        public void Stand(float dt, Vector3 goal, float goalYaw, float twist, float left, float right, float leftLeg = 1)
        {
            Walk(dt, goal, goalYaw);
            // the hips turn a little ahead of the feet and come to rest between them
            float a = Mathf.DeltaAngle(goalYaw, yaw[0]), c = Mathf.DeltaAngle(goalYaw, yaw[1]), lo = Mathf.Max(a, c) - Ahead, hi = Mathf.Min(a, c) + Ahead; Yaw = Mathf.SmoothDampAngle(Yaw, goalYaw + (lo < hi ? Mathf.Clamp(twist, lo, hi) : (lo + hi) * 0.5f), ref yawV, 0.12f, 260, dt); Quaternion q = Flat(Yaw);
            middle = Vector3.SmoothDamp(middle, (at[0] + at[1] - q * (home[0] + home[1])) * 0.5f, ref middleV, 0.06f, 9 * size, dt); Vector3 p = middle;
            // his weight goes over the foot that stands
            if (Step >= 0) { float k = Mathf.Sin(u * Mathf.PI); k *= k; p += (at[1 - Step] - at[Step]).normalized * (0.013f * size * k) + Vector3.down * (0.010f * size * k); }
            body.SetPositionAndRotation(p, q);
            // a leg never gets longer than it is: the hips come down instead, softly and a little earlier, so that no knee snaps, and rise again at their own pace
            Vector3 l = at[0] + Vector3.up * (left + up[0]), r = at[1] + Vector3.up * (right + up[1]); float need = Mathf.Max(Soft(limbs.Drop(0, l, leftLeg)), Soft(limbs.Drop(1, r))); sunk = Mathf.Max(need, sunk - dt * 0.35f * size); body.position = p + Vector3.down * sunk;
            for (int s = 0; s < 2; s++) { float tip = Step == s ? 4.5f * Mathf.Sin(u * 2 * Mathf.PI) * Mathf.Sin(u * Mathf.PI) : 0; /* the heel leaves first and lands first */ limbs.Leg(s, s == 0 ? l : r, Flat(Yaw + Mathf.DeltaAngle(Yaw, yaw[s]) * 0.5f) * new Vector3(Side(s) * 0.25f, 0, 1), Quaternion.Euler(tip, yaw[s], 0), 0.6f, s == 0 ? leftLeg : 0); }
        }

        void Walk(float dt, Vector3 goal, float goalYaw)
        {
            bool Off(int s, float move, float turn) => Away(at[s], yaw[s], s, goal, goalYaw, move, turn);
            if (Step < 0)
            {
                wait -= dt; if (!Walking && (Off(0, FarMove, FarTurn) || Off(1, FarMove, FarTurn))) { Walking = true; last = -1; wait = 0; }
                if (Walking && wait <= 0)
                {
                    bool a = Off(0, NearMove, NearTurn), c = Off(1, NearMove, NearTurn); if (!a && !c) { Walking = false; return; }
                    // one after the other; the first is the foot that opens, on the side he turns or moves to
                    int s = a != c ? a ? 0 : 1 : last >= 0 ? 1 - last : (Quaternion.Inverse(Flat(yaw[0])) * (goal - middle)).x * 10 / size + Mathf.DeltaAngle(yaw[0], goalYaw) / 30 > 0 ? 1 : 0; Begin(s, goal, goalYaw);
                }
            }
            if (Step < 0) return; u = Mathf.Min(1, u + dt / StepTime); float k = u * u * (3 - 2 * u); at[Step] = Vector3.Lerp(from, to, k); yaw[Step] = fromYaw + Mathf.DeltaAngle(fromYaw, toYaw) * k; up[Step] = Mathf.Pow(Mathf.Sin(u * Mathf.PI), 1.5f) * Lift * size;
            if (u >= 1) { at[Step] = to; yaw[Step] = toYaw; up[Step] = 0; last = Step; Step = -1; wait = Rest; }
        }

        /// <summary>Is a foot that stands on p further from its home than that?</summary>
        bool Away(Vector3 p, float turned, int s, Vector3 goal, float goalYaw, float move, float turn) { Vector3 d = goal + Flat(goalYaw) * home[s] - p; d.y = 0; move *= size; return d.sqrMagnitude > move * move || Mathf.Abs(Mathf.DeltaAngle(turned, goalYaw)) > turn; }

        /// <summary>One foot sets out for its place, as far as the other foot allows.</summary>
        void Begin(int s, Vector3 goal, float goalYaw)
        {
            int o = 1 - s; from = at[s]; fromYaw = yaw[s]; u = 0; Step = s; Steps++; toYaw = yaw[o] + Side(s) * Mathf.Clamp(Mathf.DeltaAngle(yaw[o], goalYaw) * Side(s), -Shut, Open);
            Quaternion q = Flat(yaw[o] + Mathf.DeltaAngle(yaw[o], toYaw) * 0.5f); Vector3 beside = home[s] - home[o], d = Quaternion.Inverse(q) * (goal + Flat(goalYaw) * home[s] - at[o]); d.y = 0; d.x = Side(s) * Mathf.Max(Narrow * size, d.x * Side(s)); to = at[o] + q * (beside + Vector3.ClampMagnitude(d - beside, Stride * size)); to.y = goal.y; lastStep = !Away(at[o], yaw[o], o, goal, goalYaw, NearMove, NearTurn) && !Away(to, toYaw, s, goal, goalYaw, NearMove, NearTurn);
        }
    }
}
