import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import io
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# =============================================================================
# Physics Constants (from Lua)
# =============================================================================

@dataclass
class PhysicsConstants:
    GRAVITY: float = 800.0
    FRICTION: float = 4.0
    STOP_SPEED: float = 100.0
    ACCELERATE: float = 10.0
    AIR_ACCELERATE: float = 10.0
    MIN_ACCEL_SPEED: float = 400.0  # Citadel Override - local player only
    STEP_SIZE: float = 18.0
    AIR_SPEED_CAP: float = 30.0  # Soft cap for air strafing
    
    # Updated Constants for Dash Physics
    BRAKING_FRICTION_MULTIPLIER: float = 2.5  # Extra friction when counter-strafing
    BRAKING_THRESHOLD: float = -0.3  # Alignment threshold for detecting counter-strafing
    DASH_FRICTION_OVERRIDE: float = 0.0  # No friction during dash (velocity is set by game)
    DASH_SPEED_TOLERANCE: float = 0.90  # Within 90% of bucket speed = dashing


PHYS = PhysicsConstants()


# =============================================================================
# Hero Dash Buckets (from Dashing Documentation)
# =============================================================================

# Bucket definitions: speed (u/s) and duration (s)
BUCKET_1 = {"speed": 635.0, "duration": 0.62}
BUCKET_2 = {"speed": 579.0, "duration": 0.68}
BUCKET_3 = {"speed": 562.0, "duration": 0.70}

# Hero ID to Bucket Mapping
HERO_BUCKETS = {
    # Bucket 1 (635 u/s, 0.62s)
    "hero_haze": BUCKET_1,
    "hero_tengu": BUCKET_1,  # Grey Talon
    "hero_calico": BUCKET_1,
    "hero_paradox": BUCKET_1,
    "hero_doorman": BUCKET_1,
    "hero_holliday": BUCKET_1,
    "hero_ivy": BUCKET_1,
    "hero_mina": BUCKET_1,
    
    # Bucket 2 (579 u/s, 0.68s)
    "hero_wraith": BUCKET_2,
    "hero_gigawatt": BUCKET_2,  # Seven
    "hero_inferno": BUCKET_2,  # Infernus
    "hero_viper": BUCKET_2,  # Vindicta mapped here
    "hero_billy": BUCKET_2,
    "hero_drifter": BUCKET_2,
    "hero_ladygeist": BUCKET_2,
    "hero_lash": BUCKET_2,
    "hero_mirage": BUCKET_2,
    "hero_paige": BUCKET_2,
    "hero_pocket": BUCKET_2,
    "hero_vindicta": BUCKET_2,
    "hero_viscous": BUCKET_2,
    "hero_yamato": BUCKET_2,
    "hero_astro": BUCKET_2,
    
    # Bucket 3 (562 u/s, 0.70s)
    "hero_bebop": BUCKET_3,
    "hero_dynamo": BUCKET_3,
    "hero_atlas": BUCKET_3,
    "hero_kelvin": BUCKET_3,
    "hero_forge": BUCKET_3,  # McGinnis
    "hero_krill": BUCKET_3,
    "hero_shiv": BUCKET_3,
}

DEFAULT_BUCKET = BUCKET_2  # Default to average if unknown


def get_dash_stats(hero_id: str) -> Dict[str, float]:
    """Get dash bucket stats for a hero."""
    return HERO_BUCKETS.get(hero_id, DEFAULT_BUCKET)


# Coasting Heuristic Configuration
@dataclass
class CoastingConfig:
    ENABLED: bool = True
    ACCEL_THRESHOLD: float = -100.0  # If accel is lower than this, assume braking/coasting
    MIN_SPEED: float = 50.0  # Below this speed, standard stop logic takes over
    REACCEL_EPSILON: float = 5.0  # If speed increases by this amount, assume input resumed
    MAX_DT: float = 0.2  # Reset history if data is older than this


COAST = CoastingConfig()

# Crouch Speeds (units/s)
CROUCH_BASE = 181.13
CROUCH_PENALTY = 166.04

# =============================================================================
# Hero Speed Data (from Lua)
# =============================================================================

HERO_SPEEDS = {
    "hero_atlas": {"move": 241.51, "sprint": 60.38, "total": 301.89},
    "hero_bebop": {"move": 243.40, "sprint": 150.94, "total": 394.34},
    "hero_punkgoat": {"move": 264.15, "sprint": 60.38, "total": 324.53},
    "hero_nano": {"move": 271.70, "sprint": 60.38, "total": 332.08},
    "hero_drifter": {"move": 260.38, "sprint": 60.38, "total": 320.75},
    "hero_dynamo": {"move": 252.83, "sprint": 60.38, "total": 313.21},
    "hero_orion": {"move": 237.74, "sprint": 60.38, "total": 298.11},
    "hero_haze": {"move": 309.43, "sprint": 60.38, "total": 369.81},
    "hero_astro": {"move": 309.43, "sprint": 60.38, "total": 369.81},
    "hero_inferno": {"move": 252.83, "sprint": 60.38, "total": 313.21},
    "hero_kelvin": {"move": 252.83, "sprint": 41.51, "total": 294.34},
    "hero_ghost": {"move": 237.74, "sprint": 98.11, "total": 335.85},
    "hero_lash": {"move": 271.70, "sprint": 79.25, "total": 350.94},
    "hero_forge": {"move": 252.83, "sprint": 60.38, "total": 313.21},
    "hero_vampirebat": {"move": 249.06, "sprint": 60.38, "total": 309.43},
    "hero_mirage": {"move": 264.15, "sprint": 60.38, "total": 324.53},
    "hero_krill": {"move": 301.89, "sprint": 60.38, "total": 362.26},
    "hero_bookworm": {"move": 260.38, "sprint": 132.08, "total": 392.45},
    "hero_chrono": {"move": 252.83, "sprint": 60.38, "total": 313.21},
    "hero_synth": {"move": 271.70, "sprint": 60.38, "total": 332.08},
    "hero_gigawatt": {"move": 252.83, "sprint": 22.64, "total": 275.47},
    "hero_shiv": {"move": 252.83, "sprint": 60.38, "total": 313.21},
    "hero_magician": {"move": 271.70, "sprint": 60.38, "total": 332.08},
    "hero_doorman": {"move": 298.11, "sprint": 60.38, "total": 358.49},
    "hero_frank": {"move": 237.74, "sprint": 41.51, "total": 279.25},
    "hero_hornet": {"move": 298.11, "sprint": 60.38, "total": 358.49},
    "hero_viscous": {"move": 271.70, "sprint": 60.38, "total": 332.08},
    "hero_viper": {"move": 260.38, "sprint": 60.38, "total": 320.75},
    "hero_warden": {"move": 237.74, "sprint": 60.38, "total": 298.11},
    "hero_wraith": {"move": 271.70, "sprint": 60.38, "total": 332.08},
    "hero_yamato": {"move": 309.43, "sprint": 60.38, "total": 369.81},
}

# Spirit Power Scaling (units per Spirit Power point)
SPIRIT_SCALING = {
    "hero_tengu": 0.31698,  # Grey Talon
    "hero_gigawatt": 0.45283,  # Seven
    "hero_viper": 0.52075,  # Sinclair/Vyper
}


def calculate_mean_speeds() -> Dict[str, float]:
    """Calculate mean values for unknown heroes."""
    sum_move, sum_sprint, sum_total, count = 0, 0, 0, 0
    for speeds in HERO_SPEEDS.values():
        sum_move += speeds["move"]
        sum_sprint += speeds["sprint"]
        sum_total += speeds["total"]
        count += 1
    return {
        "move": sum_move / count,
        "sprint": sum_sprint / count,
        "total": sum_total / count
    }


MEAN_HERO_SPEEDS = calculate_mean_speeds()


def get_hero_speeds(hero_id: str, spirit_power: float = 0) -> Dict[str, float]:
    """Get hero-specific speeds with spirit power scaling."""
    speeds = HERO_SPEEDS.get(hero_id, MEAN_HERO_SPEEDS)

    base_speed = speeds["move"]
    sprint_speed = speeds["total"]

    if hero_id in SPIRIT_SCALING:
        bonus = spirit_power * SPIRIT_SCALING[hero_id]
        base_speed += bonus
        sprint_speed += bonus

    return {
        "base": base_speed,
        "sprint": sprint_speed,
        "crouch": CROUCH_BASE
    }


# =============================================================================
# Core Physics Functions (ported from Lua)
# =============================================================================

def apply_friction(vel: np.ndarray, is_grounded: bool, dt: float, friction_multiplier: float = 1.0) -> np.ndarray:
    """
    Matches CGameMovement::Friction

    Args:
        vel: Velocity vector [vx, vy, vz]
        is_grounded: Whether entity is on ground
        dt: Delta time
        friction_multiplier: Multiplier for friction (e.g., 2.0 for counter-strafing, 0.25 for dash)

    Returns:
        Modified velocity vector
    """
    vel = vel.copy()
    speed = np.linalg.norm(vel)

    if speed < 0.1:
        return vel

    drop = 0.0

    if is_grounded:
        control = PHYS.STOP_SPEED if speed < PHYS.STOP_SPEED else speed
        drop = control * PHYS.FRICTION * friction_multiplier * dt

    new_speed = speed - drop
    if new_speed < 0:
        new_speed = 0

    if new_speed != speed and speed > 0:
        scale = new_speed / speed
        vel = vel * scale

    return vel


def apply_acceleration(vel: np.ndarray, wish_dir: np.ndarray, wish_speed: float,
                       is_grounded: bool, dt: float, use_citadel_override: bool = False) -> np.ndarray:
    """
    Matches CGameMovement::Accelerate

    Args:
        vel: Velocity vector [vx, vy, vz]
        wish_dir: Normalized direction of intended movement
        wish_speed: Desired speed
        is_grounded: Whether entity is on ground
        dt: Delta time
        use_citadel_override: Whether to use MIN_ACCEL_SPEED (local player only)

    Returns:
        Modified velocity vector
    """
    vel = vel.copy()

    current_speed = np.dot(vel, wish_dir)
    add_speed = wish_speed - current_speed

    if add_speed <= 0:
        return vel

    if is_grounded:
        effective_wish = wish_speed
        if use_citadel_override:
            effective_wish = max(wish_speed, PHYS.MIN_ACCEL_SPEED)
        accel_speed = PHYS.ACCELERATE * dt * effective_wish
    else:
        accel_speed = PHYS.AIR_ACCELERATE * dt * wish_speed

    if accel_speed > add_speed:
        accel_speed = add_speed

    vel = vel + wish_dir * accel_speed

    return vel


# =============================================================================
# Coasting State Tracker
# =============================================================================

class CoastingTracker:
    """Tracks velocity history for coasting detection per entity."""

    def __init__(self):
        self.states: Dict[int, Dict] = {}

    def update(self, ent_index: int, current_speed_2d: float, cur_time: float) -> bool:
        """
        Update coasting state for an entity.

        Returns:
            True if entity is currently coasting (decelerating without input)
        """
        if not COAST.ENABLED:
            return False

        # Get or initialize state
        if ent_index not in self.states:
            self.states[ent_index] = {
                "last_speed": current_speed_2d,
                "last_time": cur_time,
                "is_coasting": False
            }
            return False

        state = self.states[ent_index]
        dt_hist = cur_time - state["last_time"]

        # Only update if time has advanced but not too much (reset on lag)
        if dt_hist > 0 and dt_hist < COAST.MAX_DT:
            # Calculate instantaneous acceleration
            accel = (current_speed_2d - state["last_speed"]) / dt_hist

            if state["is_coasting"]:
                # Exit coasting if: Stopped OR Speeding up again
                if (current_speed_2d < COAST.MIN_SPEED or
                        current_speed_2d > state["last_speed"] + COAST.REACCEL_EPSILON):
                    state["is_coasting"] = False
            else:
                # Enter coasting if: Decelerating sharply AND still moving decently fast
                if accel < COAST.ACCEL_THRESHOLD and current_speed_2d > COAST.MIN_SPEED:
                    state["is_coasting"] = True
        elif dt_hist >= COAST.MAX_DT:
            # Stale data, reset state
            state["is_coasting"] = False

        # Update history
        state["last_speed"] = current_speed_2d
        state["last_time"] = cur_time

        return state["is_coasting"]

    def reset(self):
        """Clear all tracking state."""
        self.states.clear()


# =============================================================================
# Main Physics Predictor
# =============================================================================

class SourceEnginePredictor:
    """
    Physics-based predictor using Source engine movement mechanics.
    Ported from the Lua Prediction module.
    """

    def __init__(self, tick_rate: float = 64.0, is_local_player: bool = False):
        """
        Args:
            tick_rate: Server tick rate (ticks per second)
            is_local_player: Whether predicting local player (enables Citadel override)
        """
        self.tick_rate = tick_rate
        self.dt = 1.0 / tick_rate  # interval_per_tick
        self.is_local_player = is_local_player
        self.coasting_tracker = CoastingTracker()

    def predict_single(self, pos: np.ndarray, vel: np.ndarray, time: float,
                       is_grounded: bool, max_speed: float,
                       ent_index: int = 0, cur_time: float = 0.0,
                       is_coasting_override: Optional[bool] = None,
                       move_fwd: float = 0.0, move_side: float = 0.0, yaw: float = 0.0,
                       yaw_rate: float = 0.0, hero_id: str = '') -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict position after 'time' seconds.

        Args:
            pos: Current position [x, y, z]
            vel: Current velocity [vx, vy, vz]
            time: Time to predict ahead (seconds)
            is_grounded: Whether entity is on ground
            max_speed: Maximum movement speed for this entity
            ent_index: Entity index for coasting tracking
            cur_time: Current game time for coasting tracking
            is_coasting_override: Force coasting state (None = auto-detect)
            move_fwd: Forward/backward movement input (-1 to 1)
            move_side: Left/right movement input (-1 to 1)
            yaw: View angle in degrees
            yaw_rate: Angular velocity in degrees per second
            hero_id: Hero identifier for dash bucket lookup

        Returns:
            Tuple of (predicted_position, predicted_velocity)
        """
        pos = pos.copy().astype(float)
        vel = vel.copy().astype(float)

        # Convert to radians for physics calculations
        start_yaw_rad = np.radians(yaw)
        yaw_rate_rad = np.radians(yaw_rate)

        # Current speed for coasting and dash detection
        current_speed_2d = np.linalg.norm(vel[:2])

        # Get dash stats for this hero
        dash_stats = get_dash_stats(hero_id)

        # Coasting detection
        if is_coasting_override is not None:
            is_coasting = is_coasting_override
        else:
            is_coasting = self.coasting_tracker.update(ent_index, current_speed_2d, cur_time)

        # Simulation loop with dt clamping for safety
        MAX_PREDICT_TIME = 0.5  # Max 0.5 seconds (32 ticks at 64Hz)
        time_clamped = min(time, MAX_PREDICT_TIME)
        time_simulated = 0.0

        while time_simulated < time_clamped:
            step = min(self.dt, time_clamped - time_simulated)

            # DYNAMIC YAW UPDATE: Calculate current yaw based on rotation rate
            # This simulates the player rotating their camera during the prediction window
            current_sim_yaw = start_yaw_rad + (yaw_rate_rad * time_simulated)
            
            # Recalculate forward and right vectors based on the ROTATED yaw
            fwd_vec = np.array([np.cos(current_sim_yaw), np.sin(current_sim_yaw), 0.0])
            right_vec = np.array([-np.sin(current_sim_yaw), np.cos(current_sim_yaw), 0.0])
            
            # Recalculate wish direction based on control inputs with updated yaw
            wish_dir = (fwd_vec * move_fwd) + (right_vec * move_side)
            
            # Normalize wish direction
            wish_speed_2d = np.linalg.norm(wish_dir)
            if wish_speed_2d > 0.001:
                wish_dir = wish_dir / wish_speed_2d
            else:
                # No input - player will decelerate via friction
                wish_dir = np.array([0.0, 0.0, 0.0])

            # Recalculate speed for this step
            speed_2d = np.linalg.norm(vel[:2])

            # DASH STATE DETECTION
            # If velocity matches dash bucket speed (within tolerance), we're dashing
            is_dashing = is_grounded and (speed_2d > dash_stats["speed"] * PHYS.DASH_SPEED_TOLERANCE)

            # COUNTER-STRAFING DETECTION
            # Input opposes velocity = braking
            is_braking = False
            if speed_2d > 10 and is_grounded and not is_dashing:
                if wish_speed_2d > 0.1:
                    vel_dir_2d = vel[:2] / speed_2d
                    wish_dir_2d = wish_dir[:2] / wish_speed_2d
                    alignment = np.dot(vel_dir_2d, wish_dir_2d)
                    if alignment < PHYS.BRAKING_THRESHOLD:
                        is_braking = True

            # A. Start Gravity (half)
            if not is_grounded:
                vel[2] -= PHYS.GRAVITY * 0.5 * step

            # B. Friction (ground only)
            if is_grounded:
                vel[2] = 0
                
                if is_dashing:
                    # DASH OVERRIDE: No friction during dash - velocity is set by game
                    # The game maintains dash velocity, so we skip friction entirely
                    pass
                elif is_braking:
                    # COUNTER-STRAFING: Extra friction for sharp turns
                    vel = apply_friction(vel, True, step, PHYS.BRAKING_FRICTION_MULTIPLIER)
                else:
                    # NORMAL WALKING: Standard friction
                    vel = apply_friction(vel, True, step, 1.0)

            # C. Acceleration
            if is_dashing:
                # During dash, velocity is maintained by game - minimal acceleration applied
                # We skip acceleration to avoid "boosting" the dash
                pass
            elif is_coasting:
                # Coasting: No input, friction will slow us down
                pass
            elif wish_speed_2d < 0.001:
                # No input - skip acceleration
                pass
            elif not is_grounded:
                # Air Acceleration with cap
                current_wish_speed = min(max_speed, PHYS.AIR_SPEED_CAP)
                vel = apply_acceleration(vel, wish_dir, current_wish_speed,
                                       is_grounded, step, self.is_local_player)
            else:
                # Ground Acceleration
                vel = apply_acceleration(vel, wish_dir, max_speed,
                                       is_grounded, step, self.is_local_player)

            # D. Integrate Position
            pos = pos + vel * step

            # E. Finish Gravity (half)
            if not is_grounded:
                vel[2] -= PHYS.GRAVITY * 0.5 * step

            time_simulated += step

        return pos, vel

    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame):
        """No training needed for physics-based predictor."""
        self.coasting_tracker.reset()

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Predict position deltas for test data.

        Expects columns: vx, vy, vz, dt, x, y, z, is_grounded, is_sprinting, is_crouching,
                        hero_id (or hero_id_encoded), spirit_power, ent_index, tick,
                        move_fwd, move_side, yaw, yaw_rate
        """
        predictions = []

        for idx, row in X_test.iterrows():
            # Extract state
            pos = np.array([row['x'], row['y'], row['z']])
            vel = np.array([row['vx'], row['vy'], row['vz']])
            dt = row['dt']
            is_grounded = bool(row.get('is_grounded', True))
            is_sprinting = bool(row.get('is_sprinting', False))
            is_crouching = bool(row.get('is_crouching', False))

            # Extract control inputs (critical for accurate prediction)
            move_fwd = float(row.get('move_fwd', 0.0))
            move_side = float(row.get('move_side', 0.0))
            yaw = float(row.get('yaw', 0.0))
            yaw_rate = float(row.get('yaw_rate', 0.0))

            # Get hero speeds
            hero_id = row.get('hero_id', '')
            spirit_power = row.get('spirit_power', 0)
            speeds = get_hero_speeds(hero_id, spirit_power)

            # Determine max speed based on state
            if is_sprinting:
                max_speed = speeds["sprint"]
            elif is_crouching:
                max_speed = speeds["crouch"]
            else:
                max_speed = speeds["base"]

            # Entity tracking
            ent_index = int(row.get('ent_index', 0))
            cur_time = float(row.get('tick', idx)) / self.tick_rate

            # Predict using control inputs, yaw rate, and hero_id for dash detection
            new_pos, _ = self.predict_single(
                pos, vel, dt, is_grounded, max_speed,
                ent_index=ent_index, cur_time=cur_time,
                move_fwd=move_fwd, move_side=move_side, yaw=yaw, yaw_rate=yaw_rate,
                hero_id=hero_id
            )

            # Calculate delta
            delta = new_pos - pos
            predictions.append(delta)

        return np.array(predictions)


# =============================================================================
# Simple Baseline Predictors
# =============================================================================

class BasePredictor:
    """Interface for any model you want to test."""

    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame):
        raise NotImplementedError

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class ConstantVelocityBaseline(BasePredictor):
    """
    A 'dumb' baseline that assumes velocity remains constant.
    Prediction: Delta = Current Velocity * dt
    """

    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame):
        pass  # No training needed

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        preds = np.zeros((len(X_test), 3))
        preds[:, 0] = X_test['vx'].values * X_test['dt'].values
        preds[:, 1] = X_test['vy'].values * X_test['dt'].values
        preds[:, 2] = X_test['vz'].values * X_test['dt'].values
        return preds


class FrictionOnlyPredictor(BasePredictor):
    """
    Applies only friction (no acceleration), useful to test friction model.
    """

    def __init__(self, tick_rate: float = 64.0):
        self.tick_rate = tick_rate
        self.dt = 1.0 / tick_rate

    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame):
        pass

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        predictions = []

        for idx, row in X_test.iterrows():
            pos = np.array([row['x'], row['y'], row['z']])
            vel = np.array([row['vx'], row['vy'], row['vz']])
            pred_dt = row['dt']
            is_grounded = bool(row.get('is_grounded', True))

            time_simulated = 0.0
            while time_simulated < pred_dt:
                step = min(self.dt, pred_dt - time_simulated)

                if is_grounded:
                    vel[2] = 0
                    vel = apply_friction(vel, True, step)
                else:
                    vel[2] -= PHYS.GRAVITY * step

                pos = pos + vel * step
                time_simulated += step

            delta = pos - np.array([row['x'], row['y'], row['z']])
            predictions.append(delta)

        return np.array(predictions)


# =============================================================================
# Data Loading
# =============================================================================

class DeadlockDataLoader:
    """Loads and preprocesses CSV data for the backtester."""

    def __init__(self, csv_source):
        """
        Args:
            csv_source: File path, string content, or DataFrame
        """
        if isinstance(csv_source, pd.DataFrame):
            self.df = csv_source
        elif isinstance(csv_source, str):
            try:
                if "\n" in csv_source:
                    self.df = pd.read_csv(io.StringIO(csv_source))
                else:
                    self.df = pd.read_csv(csv_source)
            except Exception:
                self.df = pd.read_csv(io.StringIO(csv_source))
        else:
            raise ValueError(f"Unsupported csv_source type: {type(csv_source)}")

    def preprocess(self, lookahead_ticks: int = 1) -> pd.DataFrame:
        """
        Preprocess data for backtesting.

        Args:
            lookahead_ticks: How many ticks ahead to predict (default 1)

        Returns:
            Processed DataFrame with target columns
        """
        df = self.df.copy()

        # 1. Sort by entity and time
        df = df.sort_values(by=['ent_index', 'tick']).reset_index(drop=True)

        # 2. Encode hero_id if present
        if 'hero_id' in df.columns:
            le = LabelEncoder()
            df['hero_id_encoded'] = le.fit_transform(df['hero_id'].astype(str))

        # 3. Ensure required columns exist with defaults
        required_cols = {
            'is_grounded': True,
            'is_sprinting': False,
            'is_crouching': False,
            'spirit_power': 0,
            'move_fwd': 0,
            'move_side': 0,
            'buttons': 0,
            'pitch': 0,
            'yaw': 0,
        }
        for col, default in required_cols.items():
            if col not in df.columns:
                df[col] = default

        # 4. Calculate dt between ticks (assume 64 tick if not calculable)
        df['dt'] = df.groupby('ent_index')['tick'].diff().fillna(1) / 64.0
        
        # 5. Calculate Yaw Rate (angular velocity in degrees/second)
        # Calculate difference in yaw, handling the 180/-180 wrap-around
        df['yaw_diff'] = df.groupby('ent_index')['yaw'].diff().fillna(0)
        
        # Normalize angle difference to [-180, 180]
        # This handles cases where yaw jumps from 179 to -179
        df['yaw_diff'] = (df['yaw_diff'] + 180) % 360 - 180
        
        # Calculate rate (degrees per second)
        # Avoid division by zero if dt is 0 for some reason
        df['yaw_rate'] = df['yaw_diff'] / df['dt'].replace(0, 1/64.0)

        # 6. Create targets (position at T+lookahead minus position at T)
        df['target_dx'] = df.groupby('ent_index')['x'].shift(-lookahead_ticks) - df['x']
        df['target_dy'] = df.groupby('ent_index')['y'].shift(-lookahead_ticks) - df['y']
        df['target_dz'] = df.groupby('ent_index')['z'].shift(-lookahead_ticks) - df['z']

        # 7. Drop rows without targets
        df = df.dropna(subset=['target_dx', 'target_dy', 'target_dz'])

        return df


def load_csvs_from_folder(folder_path: str) -> pd.DataFrame:
    """
    Load all CSV files from a folder and concatenate them.

    Args:
        folder_path: Path to folder containing CSV files

    Returns:
        Combined DataFrame from all CSVs
    """
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    csv_files = list(folder.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {folder_path}")

    print(f"Found {len(csv_files)} CSV file(s) in '{folder_path}':")
    for f in csv_files:
        print(f"  - {f.name}")

    dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            df['source_file'] = csv_file.name  # Track source
            dfs.append(df)
            print(f"  Loaded {len(df)} rows from {csv_file.name}")
        except Exception as e:
            print(f"  WARNING: Failed to load {csv_file.name}: {e}")

    if not dfs:
        raise ValueError("No CSV files could be loaded successfully")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows loaded: {len(combined)}")

    return combined


# =============================================================================
# Backtester
# =============================================================================

class Backtester:
    """Runs backtests comparing different prediction models."""

    def __init__(self, processed_df: pd.DataFrame):
        self.df = processed_df

        # Feature columns
        self.features_identity = ['hero_id_encoded', 'spirit_power']
        self.features_state = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'pitch', 'yaw', 'yaw_rate',
                               'is_grounded', 'is_sprinting', 'is_crouching']
        self.features_control = ['move_fwd', 'move_side', 'buttons']
        self.features_time = ['dt']
        self.features_tracking = ['ent_index', 'tick']

        # Build feature list from available columns
        all_features = (self.features_time + self.features_identity +
                        self.features_state + self.features_control +
                        self.features_tracking)
        self.feature_cols = [c for c in all_features if c in self.df.columns]

        # Also include hero_id if available (for physics predictor)
        if 'hero_id' in self.df.columns:
            self.feature_cols.append('hero_id')

        self.target_cols = ['target_dx', 'target_dy', 'target_dz']

    def run(self, model: BasePredictor, plot: bool = True, max_plot_points: int = 5000) -> dict:
        """
        Run backtest on full dataset (no train-test split needed for physics models).

        Args:
            model: Predictor instance
            plot: Whether to generate trajectory plot
            max_plot_points: Max points to plot (for performance)

        Returns:
            Dictionary with metrics and predictions
        """
        model_name = model.__class__.__name__
        print(f"\n{'=' * 60}")
        print(f"Running Backtest: {model_name}")
        print(f"{'=' * 60}")

        # Use full dataset for evaluation (no split needed for physics models)
        test_df = self.df

        X_test = test_df[self.feature_cols]
        y_test = test_df[self.target_cols]

        # Call train() for interface compatibility (does nothing for physics models)
        model.train(X_test, y_test)

        print(f"Evaluating on {len(X_test)} ticks...")
        predictions = model.predict(X_test)

        # Evaluate
        y_test_arr = y_test.values

        mse = mean_squared_error(y_test_arr, predictions)
        mae = mean_absolute_error(y_test_arr, predictions)

        # Per-axis metrics
        mse_x = mean_squared_error(y_test_arr[:, 0], predictions[:, 0])
        mse_y = mean_squared_error(y_test_arr[:, 1], predictions[:, 1])
        mse_z = mean_squared_error(y_test_arr[:, 2], predictions[:, 2])

        mae_x = mean_absolute_error(y_test_arr[:, 0], predictions[:, 0])
        mae_y = mean_absolute_error(y_test_arr[:, 1], predictions[:, 1])
        mae_z = mean_absolute_error(y_test_arr[:, 2], predictions[:, 2])

        # Distance error (Euclidean)
        distances = np.linalg.norm(y_test_arr - predictions, axis=1)
        mean_dist_error = np.mean(distances)
        median_dist_error = np.median(distances)
        p95_dist_error = np.percentile(distances, 95)

        print(f"\nResults for {model_name}:")
        print(f"  Overall MSE:  {mse:.6f}")
        print(f"  Overall MAE:  {mae:.6f}")
        print(f"  MSE (X/Y/Z):  {mse_x:.6f} / {mse_y:.6f} / {mse_z:.6f}")
        print(f"  MAE (X/Y/Z):  {mae_x:.6f} / {mae_y:.6f} / {mae_z:.6f}")
        print(f"  Mean Distance Error:   {mean_dist_error:.4f} units")
        print(f"  Median Distance Error: {median_dist_error:.4f} units")
        print(f"  95th Percentile Error: {p95_dist_error:.4f} units")

        if plot:
            self.plot_trajectory(test_df, predictions, title=f"Trajectory: {model_name}",
                                 max_points=max_plot_points)

        return {
            "model": model_name,
            "mse": mse,
            "mae": mae,
            "mse_xyz": (mse_x, mse_y, mse_z),
            "mae_xyz": (mae_x, mae_y, mae_z),
            "mean_dist_error": mean_dist_error,
            "median_dist_error": median_dist_error,
            "p95_dist_error": p95_dist_error,
            "predictions": predictions,
            "y_test": y_test_arr
        }

    def plot_trajectory(self, test_df: pd.DataFrame, predictions: np.ndarray,
                        title: str = "Trajectory", max_points: int = 5000):
        """
        Reconstruct and plot trajectory from deltas.
        """
        # Sample if too many points
        if len(test_df) > max_points:
            indices = np.linspace(0, len(test_df) - 1, max_points, dtype=int)
            test_df = test_df.iloc[indices]
            predictions = predictions[indices]

        start_x = test_df.iloc[0]['x']
        start_y = test_df.iloc[0]['y']

        # Actual path
        actual_dx = test_df['target_dx'].values
        actual_dy = test_df['target_dy'].values
        actual_path_x = np.cumsum(np.insert(actual_dx, 0, 0)) + start_x
        actual_path_y = np.cumsum(np.insert(actual_dy, 0, 0)) + start_y

        # Predicted path
        pred_path_x = np.cumsum(np.insert(predictions[:, 0], 0, 0)) + start_x
        pred_path_y = np.cumsum(np.insert(predictions[:, 1], 0, 0)) + start_y

        plt.figure(figsize=(12, 8))
        plt.plot(actual_path_x, actual_path_y, label='Actual Path',
                 color='black', alpha=0.7, linewidth=1)
        plt.plot(pred_path_x, pred_path_y, label='Predicted Path',
                 color='red', linestyle='--', alpha=0.7, linewidth=1)
        plt.scatter([start_x], [start_y], color='green', s=100,
                    zorder=5, label='Start')
        plt.title(title)
        plt.xlabel('X Position (units)')
        plt.ylabel('Y Position (units)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f"{title.replace(' ', '_').replace(':', '')}.png", dpi=150)
        plt.close()
        print(f"  Plot saved: {title.replace(' ', '_').replace(':', '')}.png")

    def compare_models(self, models: list) -> pd.DataFrame:
        """
        Compare multiple models and return results table.
        """
        results = []
        for model in models:
            result = self.run(model, plot=True)
            results.append({
                "Model": result["model"],
                "MSE": result["mse"],
                "MAE": result["mae"],
                "Mean Dist Error": result["mean_dist_error"],
                "Median Dist Error": result["median_dist_error"],
                "95th % Error": result["p95_dist_error"]
            })

        df_results = pd.DataFrame(results)
        print("\n" + "=" * 60)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 60)
        print(df_results.to_string(index=False))

        return df_results

    def compare_models_per_file(self, models: list) -> pd.DataFrame:
        """
        Compare multiple models with separate reports for each source file.
        
        Args:
            models: List of predictor instances
            
        Returns:
            DataFrame with per-file metrics for all models
        """
        if 'source_file' not in self.df.columns:
            print("WARNING: 'source_file' column not found. Running overall comparison only.")
            return self.compare_models(models)
        
        source_files = self.df['source_file'].unique()
        print(f"\nFound {len(source_files)} source file(s) to analyze separately")
        
        all_results = []
        
        for source_file in source_files:
            print("\n" + "=" * 60)
            print(f"ANALYZING: {source_file}")
            print("=" * 60)
            
            # Filter data for this file
            file_df = self.df[self.df['source_file'] == source_file].copy()
            print(f"Samples from this file: {len(file_df)}")
            
            # Create temporary backtester for this file
            temp_backtester = Backtester(file_df)
            
            for model in models:
                model_name = model.__class__.__name__
                print(f"\n--- Testing {model_name} on {source_file} ---")
                
                X_test = file_df[temp_backtester.feature_cols]
                y_test = file_df[temp_backtester.target_cols]
                
                # Train (does nothing for physics models)
                model.train(X_test, y_test)
                
                # Predict
                predictions = model.predict(X_test)
                y_test_arr = y_test.values
                
                # Calculate metrics
                mse = mean_squared_error(y_test_arr, predictions)
                mae = mean_absolute_error(y_test_arr, predictions)
                
                mse_x = mean_squared_error(y_test_arr[:, 0], predictions[:, 0])
                mse_y = mean_squared_error(y_test_arr[:, 1], predictions[:, 1])
                mse_z = mean_squared_error(y_test_arr[:, 2], predictions[:, 2])
                
                mae_x = mean_absolute_error(y_test_arr[:, 0], predictions[:, 0])
                mae_y = mean_absolute_error(y_test_arr[:, 1], predictions[:, 1])
                mae_z = mean_absolute_error(y_test_arr[:, 2], predictions[:, 2])
                
                distances = np.linalg.norm(y_test_arr - predictions, axis=1)
                mean_dist_error = np.mean(distances)
                median_dist_error = np.median(distances)
                p95_dist_error = np.percentile(distances, 95)
                
                print(f"  MSE: {mse:.6f}, MAE: {mae:.6f}")
                print(f"  Mean Distance Error: {mean_dist_error:.4f} units")
                print(f"  Median Distance Error: {median_dist_error:.4f} units")
                print(f"  95th Percentile Error: {p95_dist_error:.4f} units")
                
                # Generate individual plot for this file + model
                safe_filename = source_file.replace('.csv', '').replace(' ', '_')
                plot_title = f"Trajectory_{model_name}_{safe_filename}"
                temp_backtester.plot_trajectory(
                    file_df, predictions, 
                    title=plot_title,
                    max_points=5000
                )
                
                all_results.append({
                    "Source File": source_file,
                    "Model": model_name,
                    "Samples": len(file_df),
                    "MSE": mse,
                    "MAE": mae,
                    "MSE_X": mse_x,
                    "MSE_Y": mse_y,
                    "MSE_Z": mse_z,
                    "MAE_X": mae_x,
                    "MAE_Y": mae_y,
                    "MAE_Z": mae_z,
                    "Mean Dist Error": mean_dist_error,
                    "Median Dist Error": median_dist_error,
                    "95th % Error": p95_dist_error
                })
        
        df_results = pd.DataFrame(all_results)
        
        print("\n" + "=" * 80)
        print("PER-FILE MODEL COMPARISON SUMMARY")
        print("=" * 80)
        print(df_results.to_string(index=False))
        
        return df_results


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Main entry point - loads CSVs from backtest_input folder and runs backtests."""

    INPUT_FOLDER = "backtest_input"

    print("=" * 60)
    print("DEADLOCK MOVEMENT PREDICTION BACKTESTER")
    print("=" * 60)

    # Load all CSVs from folder
    try:
        combined_df = load_csvs_from_folder(INPUT_FOLDER)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print(f"\nPlease create a '{INPUT_FOLDER}' folder and add CSV files.")
        print("Expected CSV columns: tick, ent_index, x, y, z, vx, vy, vz, ...")
        return

    # Preprocess
    print("\nPreprocessing data...")
    loader = DeadlockDataLoader(combined_df)
    df_processed = loader.preprocess(lookahead_ticks=1)
    print(f"Processed {len(df_processed)} samples")

    # Initialize backtester
    backtester = Backtester(df_processed)

    # Define models to test
    models = [
        ConstantVelocityBaseline(),
        FrictionOnlyPredictor(tick_rate=64.0),
        SourceEnginePredictor(tick_rate=64.0, is_local_player=False),
    ]

    # Run per-file comparison
    print("\n" + "=" * 60)
    print("RUNNING PER-FILE ANALYSIS")
    print("=" * 60)
    per_file_results = backtester.compare_models_per_file(models)

    # Save per-file results
    per_file_results.to_csv("backtest_results_per_file.csv", index=False)
    print(f"\n\nPer-file results saved to backtest_results_per_file.csv")

    # Also run overall comparison
    print("\n\n" + "=" * 60)
    print("RUNNING OVERALL ANALYSIS (ALL FILES COMBINED)")
    print("=" * 60)
    overall_results = backtester.compare_models(models)

    # Save overall results
    overall_results.to_csv("backtest_results_overall.csv", index=False)
    print(f"\nOverall results saved to backtest_results_overall.csv")


if __name__ == "__main__":
    main()