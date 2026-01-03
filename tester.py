import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import io


class DeadlockDataLoader:
    def __init__(self, csv_data):
        """
        Ingests the raw CSV data (string or file path) and prepares it for the harness.
        """
        if isinstance(csv_data, str):
            # If a string is passed (like in the prompt), wrap it in StringIO
            try:
                if "\n" in csv_data:
                    self.df = pd.read_csv(io.StringIO(csv_data))
                else:
                    self.df = pd.read_csv(csv_data)
            except:
                self.df = pd.read_csv(io.StringIO(csv_data))
        else:
            self.df = csv_data

    def preprocess(self):
        df = self.df.copy()

        # 1. Sort by entity and time to ensure sequential integrity
        df = df.sort_values(by=['ent_index', 'tick'])

        # 2. Encode Categoricals
        if 'hero_id' in df.columns:
            le = LabelEncoder()
            df['hero_id_encoded'] = le.fit_transform(df['hero_id'])

        # 3. Create Targets (Lookahead)
        # We group by ent_index so we don't calculate a delta between two different players
        # Target = Position at T+1 minus Position at T
        df['target_dx'] = df.groupby('ent_index')['x'].shift(-1) - df['x']
        df['target_dy'] = df.groupby('ent_index')['y'].shift(-1) - df['y']
        df['target_dz'] = df.groupby('ent_index')['z'].shift(-1) - df['z']

        # 4. Drop the last row of every entity (it has no future target)
        df = df.dropna(subset=['target_dx', 'target_dy', 'target_dz'])

        return df


class BasePredictor:
    """
    Interface for any model you want to test (Linear Regression, LSTM, XGBoost, etc.)
    """

    def train(self, X_train, y_train):
        raise NotImplementedError

    def predict(self, X_test):
        raise NotImplementedError


class PhysicsBaseline(BasePredictor):
    """
    A 'dumb' baseline that assumes velocity remains constant.
    Prediction: Delta = Current Velocity * dt
    """

    def train(self, X_train, y_train):
        pass  # No training needed for physics 101

    def predict(self, X_test):
        # We assume X_test contains ['vx', 'vy', 'vz', 'dt']
        preds = pd.DataFrame(index=X_test.index)
        preds['dx'] = X_test['vx'] * X_test['dt']
        preds['dy'] = X_test['vy'] * X_test['dt']
        preds['dz'] = X_test['vz'] * X_test['dt']
        return preds.values


class Backtester:
    def __init__(self, processed_df):
        self.df = processed_df

        # Define Feature Sets based on User Prompt
        self.features_identity = ['hero_id_encoded', 'spirit_power']
        self.features_state = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'pitch', 'yaw', 'is_grounded', 'is_sprinting',
                               'is_crouching']
        self.features_control = ['move_fwd', 'move_side', 'buttons']
        self.features_time = ['dt']

        self.feature_cols = self.features_time + self.features_identity + self.features_state + self.features_control
        self.target_cols = ['target_dx', 'target_dy', 'target_dz']

    def run(self, model_class, split_ratio=0.8):
        """
        Runs the backtest using a time-series split.
        """
        print(f"--- Running Backtest: {model_class.__class__.__name__} ---")

        # 1. Time Series Split (Do NOT shuffle game ticks)
        split_idx = int(len(self.df) * split_ratio)

        train_df = self.df.iloc[:split_idx]
        test_df = self.df.iloc[split_idx:]

        X_train = train_df[self.feature_cols]
        y_train = train_df[self.target_cols]

        X_test = test_df[self.feature_cols]
        y_test = test_df[self.target_cols]

        # 2. Train
        print(f"Training on {len(X_train)} ticks...")
        model_class.train(X_train, y_train)

        # 3. Predict
        print(f"Predicting {len(X_test)} ticks...")
        predictions = model_class.predict(X_test)

        # 4. Evaluate
        mse = mean_squared_error(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)

        print(f"Results:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")

        # 5. Visualize Trajectory (Actual vs Predicted)
        self.plot_trajectory(test_df, predictions, title=f"Trajectory: {model_class.__class__.__name__}")

        return predictions, y_test

    def plot_trajectory(self, test_df, predictions, title="Trajectory"):
        """
        Reconstructs the global position path from the Deltas to visualize drift.
        """
        # Take the starting position of the test set
        start_x, start_y = test_df.iloc[0]['x'], test_df.iloc[0]['y']

        # Cumulative sum the actual Deltas
        actual_path_x = np.cumsum(np.insert(test_df['target_dx'].values, 0, 0)) + start_x
        actual_path_y = np.cumsum(np.insert(test_df['target_dy'].values, 0, 0)) + start_y

        # Cumulative sum the predicted Deltas
        pred_path_x = np.cumsum(np.insert(predictions[:, 0], 0, 0)) + start_x
        pred_path_y = np.cumsum(np.insert(predictions[:, 1], 0, 0)) + start_y

        plt.figure(figsize=(10, 6))
        plt.plot(actual_path_x, actual_path_y, label='Actual Path', color='black', alpha=0.7)
        plt.plot(pred_path_x, pred_path_y, label='Predicted Path', color='red', linestyle='--')
        plt.title(title)
        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        plt.legend()
        plt.grid(True)
        plt.show()


# --- Example Usage with the provided snippet ---

# 1. Load Data
# (Assuming 'data' contains the CSV string provided in your prompt)
# For this example, I will assume the variable `csv_text` holds your provided data.
# Replace `csv_text` with the actual file path or string variable.
try:
    loader = DeadlockDataLoader('data.csv')  # Or pass the string variable directly
except:
    # Fallback for demonstration if file doesn't exist
    print("Please ensure your CSV data is loaded into the loader.")

# 2. Process
# df_processed = loader.preprocess()

# 3. Initialize Backtester
# backtester = Backtester(df_processed)

# 4. Run Baseline (Newtonian Physics)
# backtester.run(PhysicsBaseline())