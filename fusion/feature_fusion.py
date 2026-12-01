from dataclasses import dataclass


# =========================================================
# DRIVER FEATURE FUSION
# =========================================================
#
# Combines independent AI evidence:
#
# Drowsiness
# Distraction
# Phone interaction
# Attention
#
# IMPORTANT:
# This is NOT the final risk score.
# This is the state fusion layer.
# =========================================================


@dataclass
class DriverFeatures:

    # -----------------------------------------------------
    # Drowsiness
    # -----------------------------------------------------

    drowsiness_state: str = "NORMAL"

    ear: float = 0.0

    perclos: float = 0.0

    recent_yawns: int = 0

    recent_long_closures: int = 0


    # -----------------------------------------------------
    # Attention
    # -----------------------------------------------------

    head_away: bool = False

    gaze_away: bool = False

    gaze_direction: str = "CENTER"


    # -----------------------------------------------------
    # Phone
    # -----------------------------------------------------

    phone_present: bool = False

    hand_on_phone: bool = False

    phone_interaction: bool = False

    phone_contact_duration: float = 0.0


    # -----------------------------------------------------
    # Distraction
    # -----------------------------------------------------

    distraction_state: str = "NORMAL"

    distraction_duration: float = 0.0


@dataclass
class FusionResult:

    driver_state: str

    drowsiness_active: bool

    distraction_active: bool

    phone_interaction: bool

    attention_away: bool

    evidence_level: str

    reasons: list


class FeatureFusion:

    """
    Combines driver-state evidence.

    This class deliberately does NOT calculate
    a final safety/risk score.
    """

    def __init__(self):

        self.last_state = "NORMAL"


    def fuse(
        self,
        features: DriverFeatures
    ):

        reasons = []


        # =================================================
        # 1. DROWSINESS
        # =================================================

        drowsiness_active = (
            features.drowsiness_state
            in
            [
                "DROWSINESS",
                "STRONG DROWSINESS"
            ]
        )


        if features.drowsiness_state == "STRONG DROWSINESS":

            reasons.append(
                "Strong drowsiness evidence"
            )

        elif features.drowsiness_state == "DROWSINESS":

            reasons.append(
                "Drowsiness evidence"
            )

        elif features.drowsiness_state == "POSSIBLE DROWSINESS":

            reasons.append(
                "Possible drowsiness"
            )


        # =================================================
        # 2. ATTENTION
        # =================================================

        attention_away = (

            features.head_away

            or

            features.gaze_away

        )


        if features.head_away:

            reasons.append(
                "Head away"
            )


        if features.gaze_away:

            reasons.append(
                f"Gaze {features.gaze_direction}"
            )


        # =================================================
        # 3. PHONE
        # =================================================

        phone_interaction = (

            features.phone_interaction

            and

            features.phone_contact_duration
            >=
            0.8

        )


        if phone_interaction:

            reasons.append(
                "Hand-phone interaction"
            )


        # IMPORTANT:
        #
        # Phone present alone is NOT a problem.
        #

        if (
            features.phone_present
            and
            not phone_interaction
        ):

            # Do NOT add distraction reason.

            pass


        # =================================================
        # 4. DISTRACTION
        # =================================================

        distraction_active = (

            features.distraction_state
            in
            [
                "SUSTAINED DISTRACTION"
            ]

        )


        if distraction_active:

            reasons.append(
                "Sustained distraction"
            )


        # =================================================
        # 5. DRIVER STATE
        # =================================================

        # -------------------------------------------------
        # DROWSY + DISTRACTED
        # -------------------------------------------------

        if (
            drowsiness_active
            and
            distraction_active
        ):

            driver_state = (
                "DROWSY + DISTRACTED"
            )

            evidence_level = "HIGH"


        # -------------------------------------------------
        # DROWSY
        # -------------------------------------------------

        elif drowsiness_active:

            driver_state = "DROWSY"

            evidence_level = "HIGH"


        # -------------------------------------------------
        # DISTRACTED
        # -------------------------------------------------

        elif distraction_active:

            driver_state = "DISTRACTED"

            evidence_level = "HIGH"


        # -------------------------------------------------
        # PHONE INTERACTION
        # -------------------------------------------------

        elif phone_interaction:

            driver_state = (
                "PHONE INTERACTION"
            )

            evidence_level = "MEDIUM"


        # -------------------------------------------------
        # ATTENTION AWAY
        # -------------------------------------------------

        elif attention_away:

            driver_state = (
                "ATTENTION AWAY"
            )

            evidence_level = "LOW"


        # -------------------------------------------------
        # POSSIBLE DROWSINESS
        # -------------------------------------------------

        elif (
            features.drowsiness_state
            ==
            "POSSIBLE DROWSINESS"
        ):

            driver_state = (
                "POSSIBLE DROWSINESS"
            )

            evidence_level = "LOW"


        # -------------------------------------------------
        # NORMAL
        # -------------------------------------------------

        else:

            driver_state = "NORMAL"

            evidence_level = "NONE"


        self.last_state = driver_state


        # =================================================
        # RESULT
        # =================================================

        return FusionResult(

            driver_state=driver_state,

            drowsiness_active=drowsiness_active,

            distraction_active=distraction_active,

            phone_interaction=phone_interaction,

            attention_away=attention_away,

            evidence_level=evidence_level,

            reasons=reasons

        )


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    fusion = FeatureFusion()


    # -----------------------------------------------------
    # TEST 1
    # -----------------------------------------------------

    features = DriverFeatures()

    result = fusion.fuse(
        features
    )

    print()
    print("TEST 1")
    print("State:", result.driver_state)
    print("Evidence:", result.evidence_level)
    print("Reasons:", result.reasons)


    # -----------------------------------------------------
    # TEST 2
    # -----------------------------------------------------

    features = DriverFeatures(

        phone_present=True

    )

    result = fusion.fuse(
        features
    )

    print()
    print("TEST 2")
    print("Phone Present Only")
    print("State:", result.driver_state)
    print("Evidence:", result.evidence_level)


    # -----------------------------------------------------
    # TEST 3
    # -----------------------------------------------------

    features = DriverFeatures(

        phone_present=True,

        hand_on_phone=True,

        phone_interaction=True,

        phone_contact_duration=2.0

    )

    result = fusion.fuse(
        features
    )

    print()
    print("TEST 3")
    print("Phone Interaction")
    print("State:", result.driver_state)
    print("Evidence:", result.evidence_level)


    # -----------------------------------------------------
    # TEST 4
    # -----------------------------------------------------

    features = DriverFeatures(

        drowsiness_state="DROWSINESS"

    )

    result = fusion.fuse(
        features
    )

    print()
    print("TEST 4")
    print("Drowsiness")
    print("State:", result.driver_state)
    print("Evidence:", result.evidence_level)


    # -----------------------------------------------------
    # TEST 5
    # -----------------------------------------------------

    features = DriverFeatures(

        distraction_state="SUSTAINED DISTRACTION",

        head_away=True,

        gaze_away=True,

        gaze_direction="DOWN"

    )

    result = fusion.fuse(
        features
    )

    print()
    print("TEST 5")
    print("Distraction")
    print("State:", result.driver_state)
    print("Evidence:", result.evidence_level)


    # -----------------------------------------------------
    # TEST 6
    # -----------------------------------------------------

    features = DriverFeatures(

        drowsiness_state="DROWSINESS",

        distraction_state="SUSTAINED DISTRACTION",

        head_away=True,

        gaze_away=True,

        gaze_direction="DOWN",

        phone_present=True,

        phone_interaction=True,

        phone_contact_duration=3.0

    )

    result = fusion.fuse(
        features
    )

    print()
    print("TEST 6")
    print("Drowsy + Distracted + Phone")
    print("State:", result.driver_state)
    print("Evidence:", result.evidence_level)
    print("Reasons:", result.reasons)