// V334-OMEGA: Canonical Single-Source-of-Truth Mathematical Constants (-std=c++23).
// Must remain 1:1 synchronized with atlas_memory.core.constants.CANONICAL_CONSTANTS.
#pragma once

namespace atlas::constants {

inline constexpr float kTttSpectralRadiusCap = 0.95f;
inline constexpr double kTttSpectralRadiusCapD = 0.95;

inline constexpr float kTauLex = 0.25f;
inline constexpr float kTauDense = 0.08f;
inline constexpr float kTauGraph = 0.15f;

inline constexpr float kResonanceFloor = 0.12f;
inline constexpr float kWinnerResonanceCosine = 0.15f;
inline constexpr float kMinWinnerScore = 0.18f;
inline constexpr float kMinGroundedDense = 0.15f;

inline constexpr float kPlattMu = 0.14f;
inline constexpr float kPlattBeta = 14.0f;
inline constexpr float kPlattZeroFloor = 0.06f;
inline constexpr float kPlattHinge = 0.12f;

inline constexpr float kCpofDampingFloor = 0.15f;
inline constexpr float kCpofDampingSlope = 0.75f;

inline constexpr double kFptasEps = 0.05;
inline constexpr float kFptasEpsF = 0.05f;

} // namespace atlas::constants
