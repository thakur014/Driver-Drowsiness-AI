"""
=========================================================
DRIVER ALERT ENGINE V2
=========================================================

Separates:

1. Current alert state
2. New alert event

This prevents:
- repeated alerts every frame
- misleading ALERT: NONE during CRITICAL state
- unnecessary alert spam
- incorrect recovery handling
"""

from dataclasses import dataclass, field
import time


# =========================================================
# COOLDOWN CONFIGURATION
# =========================================================

WARNING_COOLDOWN = 5.0
HIGH_RISK_COOLDOWN = 4.0
CRITICAL_COOLDOWN = 2.0


# =========================================================
# ALERT RESULT
# =========================================================

@dataclass
class AlertResult:

    # Current alert state
    alert_state: str = "NONE"

    # New alert event in this evaluation
    new_alert: bool = False

    # Recovery event
    recovered: bool = False

    # Risk information
    score: int = 0

    level: str = "SAFE"

    message: str = ""

    reasons: list = field(default_factory=list)


# =========================================================
# ALERT ENGINE
# =========================================================

class AlertEngine:

    def __init__(self):

        # Previous risk state
        self.previous_level = "SAFE"

        # Last time an actual alert event happened
        self.last_alert_time = 0.0

        # Total alert events
        self.alert_count = 0


    # =====================================================
    # COOLDOWN
    # =====================================================

    def get_cooldown(self, level):

        if level == "CRITICAL":

            return CRITICAL_COOLDOWN

        elif level == "HIGH RISK":

            return HIGH_RISK_COOLDOWN

        elif level == "WARNING":

            return WARNING_COOLDOWN

        return 0.0


    # =====================================================
    # MESSAGE
    # =====================================================

    def create_message(self, level):

        if level == "CRITICAL":

            return (
                "CRITICAL: Immediate driver attention required"
            )

        elif level == "HIGH RISK":

            return (
                "HIGH RISK: Driver safety warning"
            )

        elif level == "WARNING":

            return (
                "WARNING: Driver attention required"
            )

        return ""


    # =====================================================
    # MAIN EVALUATION
    # =====================================================

    def evaluate(
        self,
        risk_result,
        current_time=None
    ):

        if current_time is None:

            current_time = time.time()


        # -------------------------------------------------
        # Current risk information
        # -------------------------------------------------

        level = risk_result.level

        score = risk_result.score

        reasons = risk_result.reasons


        # -------------------------------------------------
        # Default values
        # -------------------------------------------------

        new_alert = False

        recovered = False


        # =================================================
        # RECOVERY
        # =================================================

        if (
            self.previous_level != "SAFE"
            and
            level == "SAFE"
        ):

            recovered = True


        # =================================================
        # LEVEL CHANGE
        # =================================================

        level_changed = (
            level != self.previous_level
        )


        # =================================================
        # COOLDOWN
        # =================================================

        cooldown = self.get_cooldown(level)

        time_since_alert = (
            current_time -
            self.last_alert_time
        )

        cooldown_finished = (
            time_since_alert >= cooldown
        )


        # =================================================
        # NEW ALERT EVENT
        # =================================================

        if level == "WARNING":

            # Entering warning
            if level_changed:

                new_alert = True

            # Repeat after cooldown
            elif cooldown_finished:

                new_alert = True


        elif level == "HIGH RISK":

            # Escalation into high risk
            if (
                level_changed
                and
                self.previous_level
                in
                [
                    "SAFE",
                    "WARNING"
                ]
            ):

                new_alert = True

            # Repeat after cooldown
            elif cooldown_finished:

                new_alert = True


        elif level == "CRITICAL":

            # Entering critical
            if level_changed:

                new_alert = True

            # Repeat after cooldown
            elif cooldown_finished:

                new_alert = True


        # =================================================
        # UPDATE ALERT TIMER
        # =================================================

        if new_alert:

            self.last_alert_time = current_time

            self.alert_count += 1


        # =================================================
        # CURRENT ALERT STATE
        # =================================================

        if level == "CRITICAL":

            alert_state = "CRITICAL"

        elif level == "HIGH RISK":

            alert_state = "HIGH RISK"

        elif level == "WARNING":

            alert_state = "WARNING"

        else:

            alert_state = "NONE"


        # =================================================
        # MESSAGE
        # =================================================

        if new_alert:

            message = self.create_message(
                level
            )

        else:

            message = ""


        # =================================================
        # UPDATE PREVIOUS STATE
        # =================================================

        self.previous_level = level


        # =================================================
        # RETURN
        # =================================================

        return AlertResult(

            alert_state=alert_state,

            new_alert=new_alert,

            recovered=recovered,

            score=score,

            level=level,

            message=message,

            reasons=reasons
        )


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    from fusion.risk_engine import (
        RiskEngine,
        RiskFeatures
    )


    risk_engine = RiskEngine()

    alert_engine = AlertEngine()


    # =====================================================
    # TEST 1
    # =====================================================

    print("\n==============================")
    print("TEST 1 - NORMAL")
    print("==============================")

    features = RiskFeatures()

    risk_result = risk_engine.calculate(
        features
    )

    alert = alert_engine.evaluate(
        risk_result
    )

    print("Risk:", risk_result.score)
    print("Level:", risk_result.level)
    print("Alert State:", alert.alert_state)
    print("New Alert:", alert.new_alert)
    print("Recovered:", alert.recovered)


    # =====================================================
    # TEST 2
    # =====================================================

    print("\n==============================")
    print("TEST 2 - WARNING")
    print("==============================")

    features = RiskFeatures(
        phone_interaction=True,
        phone_contact_duration=2.0
    )

    risk_result = risk_engine.calculate(
        features
    )

    alert = alert_engine.evaluate(
        risk_result
    )

    print("Risk:", risk_result.score)
    print("Level:", risk_result.level)
    print("Alert State:", alert.alert_state)
    print("New Alert:", alert.new_alert)
    print("Message:", alert.message)


    # =====================================================
    # TEST 3
    # Same WARNING again
    # =====================================================

    print("\n==============================")
    print("TEST 3 - SAME WARNING")
    print("==============================")

    alert = alert_engine.evaluate(
        risk_result
    )

    print("Risk:", risk_result.score)
    print("Level:", risk_result.level)
    print("Alert State:", alert.alert_state)
    print("New Alert:", alert.new_alert)


    # =====================================================
    # TEST 4
    # CRITICAL
    # =====================================================

    print("\n==============================")
    print("TEST 4 - CRITICAL")
    print("==============================")

    features = RiskFeatures(
        drowsiness_state="DROWSINESS",
        perclos=35,
        recent_long_closures=2,
        recent_yawns=4,
        head_away=True,
        gaze_away=True,
        phone_interaction=True,
        phone_contact_duration=3.0,
        distraction_state="SUSTAINED DISTRACTION"
    )

    risk_result = risk_engine.calculate(
        features
    )

    alert = alert_engine.evaluate(
        risk_result
    )

    print("Risk:", risk_result.score)
    print("Level:", risk_result.level)
    print("Alert State:", alert.alert_state)
    print("New Alert:", alert.new_alert)
    print("Message:", alert.message)


    # =====================================================
    # TEST 5
    # Same CRITICAL again
    # =====================================================

    print("\n==============================")
    print("TEST 5 - SAME CRITICAL")
    print("==============================")

    alert = alert_engine.evaluate(
        risk_result
    )

    print("Risk:", risk_result.score)
    print("Level:", risk_result.level)
    print("Alert State:", alert.alert_state)
    print("New Alert:", alert.new_alert)


    # =====================================================
    # TEST 6
    # RECOVERY
    # =====================================================

    print("\n==============================")
    print("TEST 6 - RECOVERY")
    print("==============================")

    features = RiskFeatures()

    risk_result = risk_engine.calculate(
        features
    )

    alert = alert_engine.evaluate(
        risk_result
    )

    print("Risk:", risk_result.score)
    print("Level:", risk_result.level)
    print("Alert State:", alert.alert_state)
    print("New Alert:", alert.new_alert)
    print("Recovered:", alert.recovered)


    # =====================================================
    # SUMMARY
    # =====================================================

    print("\n==============================")
    print("ALERT ENGINE V2 TEST COMPLETE")
    print("==============================")

    print(
        "Total Alert Events:",
        alert_engine.alert_count
    )