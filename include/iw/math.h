// Small fixed-size math used by the core. Model space is ARDY's: metres,
// Y up, +Z forward at heading 0, +X to the character's left.
#pragma once
#include <algorithm>
#include <cmath>

namespace iw {

inline constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x = 0, z = 0;
    Vec2 operator+(Vec2 o) const { return {x + o.x, z + o.z}; }
    Vec2 operator-(Vec2 o) const { return {x - o.x, z - o.z}; }
    Vec2 operator*(float s) const { return {x * s, z * s}; }
    float dot(Vec2 o) const { return x * o.x + z * o.z; }
    float cross(Vec2 o) const { return x * o.z - z * o.x; }
    float length() const { return std::sqrt(x * x + z * z); }
    Vec2 normalized() const {
        float l = length();
        return l > 1e-8f ? Vec2{x / l, z / l} : Vec2{0, 0};
    }
};

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(Vec3 o) { x += o.x; y += o.y; z += o.z; return *this; }
    float dot(Vec3 o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(Vec3 o) const { return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x}; }
    float length() const { return std::sqrt(dot(*this)); }
    Vec3 normalized() const {
        float l = length();
        return l > 1e-8f ? *this * (1.0f / l) : Vec3{0, 0, 0};
    }
    bool finite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
};

inline Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
inline float lerp(float a, float b, float t) { return a + (b - a) * t; }

// Wrap to (-pi, pi].
inline float wrapAngle(float a) {
    a = std::fmod(a + kPi, 2 * kPi);
    if (a <= 0) a += 2 * kPi;
    return a - kPi;
}
inline float lerpAngle(float a, float b, float t) { return a + wrapAngle(b - a) * t; }

// Heading h faces (sin h, cos h) in the ground plane.
inline Vec2 headingDir(float h) { return {std::sin(h), std::cos(h)}; }
inline float headingOf(Vec2 d) { return std::atan2(d.x, d.z); }

// Row-major 3x3 rotation; v' = M v.
struct Mat3 {
    float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    Vec3 operator*(Vec3 v) const {
        return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
                m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
    }
    Mat3 operator*(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][0] * o.m[0][j] + m[i][1] * o.m[1][j] + m[i][2] * o.m[2][j];
        return r;
    }
    Mat3 transposed() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[j][i];
        return r;
    }
    Vec3 col(int j) const { return {m[0][j], m[1][j], m[2][j]}; }
    static Mat3 fromCols(Vec3 a, Vec3 b, Vec3 c) {
        Mat3 r;
        r.m[0][0] = a.x; r.m[1][0] = a.y; r.m[2][0] = a.z;
        r.m[0][1] = b.x; r.m[1][1] = b.y; r.m[2][1] = b.z;
        r.m[0][2] = c.x; r.m[1][2] = c.y; r.m[2][2] = c.z;
        return r;
    }
    static Mat3 rotY(float a) {
        float c = std::cos(a), s = std::sin(a);
        Mat3 r;
        r.m[0][0] = c; r.m[0][2] = s; r.m[2][0] = -s; r.m[2][2] = c;
        return r;
    }
};

struct Quat {
    float w = 1, x = 0, y = 0, z = 0;
    Quat operator*(Quat o) const {
        return {w * o.w - x * o.x - y * o.y - z * o.z, w * o.x + x * o.w + y * o.z - z * o.y,
                w * o.y - x * o.z + y * o.w + z * o.x, w * o.z + x * o.y - y * o.x + z * o.w};
    }
    Quat conj() const { return {w, -x, -y, -z}; }
    float dot(Quat o) const { return w * o.w + x * o.x + y * o.y + z * o.z; }
    Quat normalized() const {
        float l = std::sqrt(dot(*this));
        return l > 1e-12f ? Quat{w / l, x / l, y / l, z / l} : Quat{};
    }
    Vec3 rotate(Vec3 v) const {
        Vec3 u{x, y, z};
        Vec3 t = u.cross(v) * 2.0f;
        return v + t * w + u.cross(t);
    }
    bool finite() const { return std::isfinite(w) && std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
    static Quat axisAngle(Vec3 axis, float a) {
        Vec3 n = axis.normalized();
        float s = std::sin(a * 0.5f);
        return {std::cos(a * 0.5f), n.x * s, n.y * s, n.z * s};
    }
    static Quat rotY(float a) { return {std::cos(a * 0.5f), 0, std::sin(a * 0.5f), 0}; }
    // Shortest rotation taking unit a onto unit b.
    static Quat between(Vec3 a, Vec3 b) {
        float d = a.dot(b);
        if (d < -0.99999f) {
            Vec3 o = std::fabs(a.x) < 0.9f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
            return axisAngle(a.cross(o), kPi);
        }
        Vec3 c = a.cross(b);
        return Quat{1 + d, c.x, c.y, c.z}.normalized();
    }
};

inline Mat3 toMat(Quat q) {
    Mat3 r;
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    r.m[0][0] = 1 - 2 * (yy + zz); r.m[0][1] = 2 * (xy - wz); r.m[0][2] = 2 * (xz + wy);
    r.m[1][0] = 2 * (xy + wz); r.m[1][1] = 1 - 2 * (xx + zz); r.m[1][2] = 2 * (yz - wx);
    r.m[2][0] = 2 * (xz - wy); r.m[2][1] = 2 * (yz + wx); r.m[2][2] = 1 - 2 * (xx + yy);
    return r;
}

inline Quat toQuat(const Mat3& a) {
    float t = a.m[0][0] + a.m[1][1] + a.m[2][2];
    Quat q;
    if (t > 0) {
        float s = std::sqrt(t + 1) * 2;
        q = {0.25f * s, (a.m[2][1] - a.m[1][2]) / s, (a.m[0][2] - a.m[2][0]) / s, (a.m[1][0] - a.m[0][1]) / s};
    } else if (a.m[0][0] > a.m[1][1] && a.m[0][0] > a.m[2][2]) {
        float s = std::sqrt(1 + a.m[0][0] - a.m[1][1] - a.m[2][2]) * 2;
        q = {(a.m[2][1] - a.m[1][2]) / s, 0.25f * s, (a.m[0][1] + a.m[1][0]) / s, (a.m[0][2] + a.m[2][0]) / s};
    } else if (a.m[1][1] > a.m[2][2]) {
        float s = std::sqrt(1 + a.m[1][1] - a.m[0][0] - a.m[2][2]) * 2;
        q = {(a.m[0][2] - a.m[2][0]) / s, (a.m[0][1] + a.m[1][0]) / s, 0.25f * s, (a.m[1][2] + a.m[2][1]) / s};
    } else {
        float s = std::sqrt(1 + a.m[2][2] - a.m[0][0] - a.m[1][1]) * 2;
        q = {(a.m[1][0] - a.m[0][1]) / s, (a.m[0][2] + a.m[2][0]) / s, (a.m[1][2] + a.m[2][1]) / s, 0.25f * s};
    }
    return q.normalized();
}

inline Quat nlerp(Quat a, Quat b, float t) {
    if (a.dot(b) < 0) b = {-b.w, -b.x, -b.y, -b.z};
    return Quat{a.w + (b.w - a.w) * t, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}
        .normalized();
}

// Rotation vector (axis * angle) of the shortest arc of q.
inline Vec3 toRotVec(Quat q) {
    if (q.w < 0) q = {-q.w, -q.x, -q.y, -q.z};
    Vec3 v{q.x, q.y, q.z};
    float s = v.length();
    if (s < 1e-7f) return v * 2.0f;
    return v * (2.0f * std::atan2(s, q.w) / s);
}
inline Quat fromRotVec(Vec3 r) {
    float a = r.length();
    if (a < 1e-7f) return Quat{1, r.x * 0.5f, r.y * 0.5f, r.z * 0.5f}.normalized();
    return Quat::axisAngle(r, a);
}

// Continuous 6D rotation: matrix column 0 then column 1.
inline void toCont6d(const Mat3& a, float* out) {
    out[0] = a.m[0][0]; out[1] = a.m[1][0]; out[2] = a.m[2][0];
    out[3] = a.m[0][1]; out[4] = a.m[1][1]; out[5] = a.m[2][1];
}
inline Mat3 fromCont6d(const float* d) {
    Vec3 a{d[0], d[1], d[2]}, b{d[3], d[4], d[5]};
    Vec3 x = a.normalized();
    Vec3 z = x.cross(b).normalized();
    Vec3 y = z.cross(x);
    return Mat3::fromCols(x, y, z);
}

// Fraction of a gap that remains after `dt` when it halves every `halflife`.
// How far a two-bone limb of length `chain` is stretched toward something
// `distance` away: all the way while it is well bent, and over its last
// degrees ever more slowly, never quite straight. A limb clamped at its full
// length snaps straight and locks there, which reads as a hyperextended knee
// that pops; eased, it straightens as a leg does.
inline float softReach(float distance, float chain) {
    const float soft = 0.008f * chain, from = 0.998f * chain - soft;
    if (distance <= from) return distance;
    return from + soft * (1.0f - std::exp(-(distance - from) / soft));
}

inline float decay(float dt, float halflife) {
    return halflife > 1e-5f ? std::exp(-0.69314718f * dt / halflife) : 0.0f;
}

// Critically damped spring: `x` follows `goal` without overshoot and with a
// continuous velocity `v`. `halflife` is the time for half of a step change.
inline void springTo(float* x, float* v, float goal, float halflife, float dt) {
    const float y = 2.0f * 0.69314718f / std::max(halflife, 1e-4f);  // damping / 2
    const float j0 = *x - goal, j1 = *v + j0 * y, e = std::exp(-y * dt);
    *x = e * (j0 + j1 * dt) + goal;
    *v = e * (*v - j1 * y * dt);
}

inline float smoothstep(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

}  // namespace iw
