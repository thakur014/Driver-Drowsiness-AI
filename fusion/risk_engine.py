"""
=========================================================
DRIVER RISK ENGINE
=========================================================

Purpose:
    Convert multiple driver-behaviour signals into an
    explainable safety/risk score.

Risk score:
    0   = very low risk
    100 = very high risk

Important:
    A single weak signal should not immediately create
    critical risk. Multiple and sustained signals increase
    the risk.
"""

from dataclasses import dataclass, field
from typing import List


# =========================================================
# CONFIGURATION
# =========================================================

MAX_RISK_SCORE = 100


# Individual risk contributions
PERCLOS_WARNING = 15
PERCLOS_HIGH = 25
PERCLOS_CRITICAL = 35

LONG_CLOSURE_RISK = 20
RECENT_YAWN_RISK = 5

HEAD_AWAY_RISK = 10
GAZE_AWAY_RISK = 10

PHONE_INTERACTION_RISK = 25
SUSTAINED_DISTRACTION_RISK = 25

POSSIBLE_DROWSINESS_RISK = 15
DROWSINESS_RISK = 30


# =========================================================
# RISK LEVELS
# =========================================================

SAFE_LIMIT = 24
WARNING_LIMIT = 49
HIGH_LIMIT = 74


# =========================================================
# DRIVER RISK FEATURES
# =========================================================

@dataclass
class RiskFeatures:

    # Drowsiness
    drowsiness_state: str = "NORMAL"
    perclos: float = 0.0
    recent_long_closures: int = 0
    recent_yawns: int = 0

    # Attention
    head_away: bool = False
    gaze_away: bool = False

    # Phone
    phone_present: bool = False
    phone_interaction: bool = False
    phone_contact_duration: float = 0.0

    # Distraction
    distraction_state: str = "NORMAL"
    distraction_duration: float = 0.0


# =========================================================
# RISK RESULT
# =========================================================

@dataclass
class RiskResult:

    score: int = 0
    level: str = "SAFE"

    reasons: List[str] = field(default_factory=list)

    # Useful for dashboard / future database
    drowsiness_risk: int = 0
    distraction_risk: int = 0
    phone_risk: int = 0


# =========================================================
# RISK ENGINE
# =========================================================

class RiskEngine:

    def __init__(self):

        self.last_score = 0

    # -----------------------------------------------------
    # PERCLOS RISK
    # -----------------------------------------------------

    def calculate_perclos_risk(self, perclos):

        if perclos >= PERCLOS_CRITICAL:
            return 35, "Very high PERCLOS"

        elif perclos >= PERCLOS_HIGH:
            return 25, "High PERCLOS"

        elif perclos >= PERCLOS_WARNING:
            return 15, "Elevated PERCLOS"

        return 0, None

    # -----------------------------------------------------
    # DROWSINESS
    # -----------------------------------------------------

    def calculate_drowsiness_risk(self, features):

        risk = 0
        reasons = []

        # Current drowsiness state
        if features.drowsiness_state == "DROWSY":

            risk += DROWSINESS_RISK
            reasons.append("Drowsiness detected")

        elif features.drowsiness_state == "POSSIBLE DROWSINESS":

            risk += POSSIBLE_DROWSINESS_RISK
            reasons.append("Possible drowsiness")

        # PERCLOS
        perclos_risk, perclos_reason = \
            self.calculate_perclos_risk(features.perclos)

        risk += perclos_risk

        if perclos_reason:
            reasons.append(perclos_reason)

        # Long eye closures
        if features.recent_long_closures > 0:

            risk += LONG_CLOSURE_RISK

            reasons.append(
                f"Recent long eye closure "
                f"({features.recent_long_closures})"
            )

        # Yawning
        if features.recent_yawns >= 3:

            risk += RECENT_YAWN_RISK

            reasons.append(
                f"Frequent yawning ({features.recent_yawns})"
            )

        return risk, reasons

    # -----------------------------------------------------
    # DISTRACTION
    # -----------------------------------------------------

    def calculate_distraction_risk(self, features):

        risk = 0
        reasons = []

        # Sustained distraction
        if features.distraction_state == \
                "SUSTAINED DISTRACTION":

            risk += SUSTAINED_DISTRACTION_RISK

            reasons.append(
                "Sustained distraction"
            )

        # Head away
        if features.head_away:

            risk += HEAD_AWAY_RISK

            reasons.append(
                "Head turned away"
            )

        # Gaze away
        if features.gaze_away:

            risk += GAZE_AWAY_RISK

            reasons.append(
                "Gaze away from road"
            )

        return risk, reasons

    # -----------------------------------------------------
    # PHONE
    # -----------------------------------------------------

    def calculate_phone_risk(self, features):

        if not features.phone_interaction:
            return 0, []

        # Require sustained interaction
        if features.phone_contact_duration < 0.8:
            return 0, []

        risk = PHONE_INTERACTION_RISK

        reasons = [
            "Hand-phone interaction"
        ]

        return risk, reasons

    # -----------------------------------------------------
    # MAIN RISK CALCULATION
    # -----------------------------------------------------

    def calculate(self, features):

        total_score = 0
        reasons = []

        # ---------------------------------------------
        # DROWSINESS
        # ---------------------------------------------

        drowsiness_risk, drowsiness_reasons = \
            self.calculate_drowsiness_risk(features)

        total_score += drowsiness_risk

        reasons.extend(drowsiness_reasons)

        # ---------------------------------------------
        # DISTRACTION
        # ---------------------------------------------

        distraction_risk, distraction_reasons = \
            self.calculate_distraction_risk(features)

        total_score += distraction_risk

        reasons.extend(distraction_reasons)

        # ---------------------------------------------
        # PHONE
        # ---------------------------------------------

        phone_risk, phone_reasons = \
            self.calculate_phone_risk(features)

        total_score += phone_risk

        reasons.extend(phone_reasons)

        # ---------------------------------------------
        # LIMIT SCORE
        # ---------------------------------------------

        total_score = min(
            total_score,
            MAX_RISK_SCORE
        )

        # ---------------------------------------------
        # DETERMINE LEVEL
        # ---------------------------------------------

        if total_score <= SAFE_LIMIT:

            level = "SAFE"

        elif total_score <= WARNING_LIMIT:

            level = "WARNING"

        elif total_score <= HIGH_LIMIT:

            level = "HIGH RISK"

        else:

            level = "CRITICAL"

        # ---------------------------------------------
        # SAVE
        # ---------------------------------------------

        self.last_score = total_score

        return RiskResult(
            score=total_score,
            level=level,
            reasons=reasons,
            drowsiness_risk=drowsiness_risk,
            distraction_risk=distraction_risk,
            phone_risk=phone_risk
        )


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    engine = RiskEngine()

    # -----------------------------------------------------
    # TEST 1
    # -----------------------------------------------------

    features = RiskFeatures()

    result = engine.calculate(features)

    print("\nTEST 1 - NORMAL")
    print("Score:", result.score)
    print("Level:", result.level)
    print("Reasons:", result.reasons)

    # -----------------------------------------------------
    # TEST 2
    # -----------------------------------------------------

    features = RiskFeatures(
        drowsiness_state="POSSIBLE DROWSINESS",
        perclos=18,
        recent_long_closures=1
    )

    result = engine.calculate(features)

    print("\nTEST 2 - POSSIBLE DROWSINESS")
    print("Score:", result.score)
    print("Level:", result.level)
    print("Reasons:", result.reasons)

    # -----------------------------------------------------
    # TEST 3
    # -----------------------------------------------------

    features = RiskFeatures(
        head_away=True,
        gaze_away=True,
        distraction_state="SUSTAINED DISTRACTION"
    )

    result = engine.calculate(features)

    print("\nTEST 3 - DISTRACTION")
    print("Score:", result.score)
    print("Level:", result.level)
    print("Reasons:", result.reasons)

    # -----------------------------------------------------
    # TEST 4
    # -----------------------------------------------------

    features = RiskFeatures(
        phone_present=True,
        phone_interaction=True,
        phone_contact_duration=2.0
    )

    result = engine.calculate(features)

    print("\nTEST 4 - PHONE INTERACTION")
    print("Score:", result.score)
    print("Level:", result.level)
    print("Reasons:", result.reasons)

    # -----------------------------------------------------
    # TEST 5
    # -----------------------------------------------------

    features = RiskFeatures(
        drowsiness_state="DROWSY",
        perclos=30,
        recent_long_closures=2,
        recent_yawns=4,
        head_away=True,
        gaze_away=True,
        phone_interaction=True,
        phone_contact_duration=3.0,
        distraction_state="SUSTAINED DISTRACTION"
    )

    result = engine.calculate(features)

    print("\nTEST 5 - HIGH RISK COMBINATION")
    print("Score:", result.score)
    print("Level:", result.level)
    print("Reasons:")

    for reason in result.reasons:
        print(" -", reason)