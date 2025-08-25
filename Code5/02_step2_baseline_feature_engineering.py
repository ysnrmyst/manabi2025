# =============================================================================
# Code5 Step2: Baseline特徴量エンジニアリング（完全再設計版）
# =============================================================================
# 基準年月ベースの特徴量生成
# 生データからの目的変数生成
# train.csvは評価専用
# =============================================================================

import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import pytz
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 設定クラス
# =============================================================================

class Config:
    # パス設定
    BASE_PATH = '/content/drive/MyDrive/MDXQ'
    DATA_PATH = '/content/drive/MyDrive/MDXQ'
    OUTPUT_PATH = '/content/drive/MyDrive/MDXQ/Code5'
    EXPERIMENTS_PATH = '/content/drive/MyDrive/MDXQ/experiments'
    
    # データファイルパス
    TRAIN_CSV = 'train.csv'
    TEST_CSV = 'test.csv'
    TRANSACTION_PKL = '01_transaction_with_product.pkl'
    HOLDING_PKL = '01_holding_with_product.pkl'
    SUITABILITY_PKL = '01_filtered_suitability.pkl'
    BASE_DATES_PKL = '01_base_dates_info.pkl'
    
    # 実験設定
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    
    # モデル設定
    MODEL_PARAMS = {
        'random_state': 42,
        'max_iter': 1000
    }
    
    # 出力ファイル名
    BASELINE_FEATURES_PKL = '02_baseline_features.pkl'
    BASELINE_MODELS_PKL = '02_baseline_models.pkl'
    BASELINE_SUMMARY_PKL = '02_baseline_summary.pkl'
    BASELINE_REPORT_TXT = '02_baseline_report.txt'
    
    # ログ設定
    LOG_LEVEL = 'INFO'
    
    # タイムゾーン
    TIMEZONE = pytz.timezone('Asia/Tokyo')

# =============================================================================
# ユーティリティ関数
# =============================================================================

def get_experiment_path():
    """最新の実験フォルダを取得または作成"""
    if not os.path.exists(Config.EXPERIMENTS_PATH):
        os.makedirs(Config.EXPERIMENTS_PATH)
    
    # 既存の実験フォルダを検索
    existing_folders = [f for f in os.listdir(Config.EXPERIMENTS_PATH) 
                       if os.path.isdir(os.path.join(Config.EXPERIMENTS_PATH, f))]
    
    if existing_folders:
        # 最新のフォルダを使用
        latest_folder = sorted(existing_folders)[-1]
        experiment_path = os.path.join(Config.EXPERIMENTS_PATH, latest_folder)
        print(f"📁 既存の実験フォルダを使用: {experiment_path}")
    else:
        # 新しいフォルダを作成
        timestamp = datetime.now(Config.TIMEZONE).strftime('%Y%m%d_%H%M%S')
        experiment_path = os.path.join(Config.EXPERIMENTS_PATH, timestamp)
        os.makedirs(experiment_path)
        print(f"📁 新しい実験フォルダを作成: {experiment_path}")
    
    return experiment_path

def initialize_experiment():
    """実験環境の初期化"""
    print("🔧 実験環境の初期化中...")
    
    # 実験フォルダの取得
    experiment_path = get_experiment_path()
    
    # 必要なディレクトリの作成
    os.makedirs(experiment_path, exist_ok=True)
    
    print(f"✅ 実験環境初期化完了: {experiment_path}")
    return experiment_path

def print_experiment_header(step_name):
    """実験ヘッダーの表示"""
    timestamp = datetime.now(Config.TIMEZONE).strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')
    print("=" * 80)
    print(f"🚀 Code5 {step_name}")
    print("=" * 80)
    print(f"📅 開始時刻: {timestamp}")
    print()

def print_experiment_footer(step_name, success=True):
    """実験フッターの表示"""
    timestamp = datetime.now(Config.TIMEZONE).strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')
    print()
    print("=" * 80)
    if success:
        print(f"✅ Code5 {step_name} 成功")
    else:
        print(f"❌ Code5 {step_name} 失敗")
    print("=" * 80)
    print(f"📅 終了時刻: {timestamp}")

# =============================================================================
# データローダークラス
# =============================================================================

class DataLoader:
    """統合データのロード"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def load_integrated_data(self):
        """Step1で統合されたデータをロード"""
        print("📂 統合データのロード中...")
        
        try:
            # 各データファイルのロード
            transaction_path = os.path.join(self.experiment_path, Config.TRANSACTION_PKL)
            holding_path = os.path.join(self.experiment_path, Config.HOLDING_PKL)
            suitability_path = os.path.join(self.experiment_path, Config.SUITABILITY_PKL)
            base_dates_path = os.path.join(self.experiment_path, Config.BASE_DATES_PKL)
            
            # ファイル存在確認
            if not os.path.exists(transaction_path):
                raise FileNotFoundError(f"約定データファイルが見つかりません: {transaction_path}")
            
            # データロード
            transaction_data = pd.read_pickle(transaction_path)
            holding_data = pd.read_pickle(holding_path) if os.path.exists(holding_path) else {}
            suitability_data = pd.read_pickle(suitability_path) if os.path.exists(suitability_path) else {}
            base_dates_info = pd.read_pickle(base_dates_path) if os.path.exists(base_dates_path) else {}
            
            # データ形式の確認と変換
            if isinstance(transaction_data, dict):
                transaction_df = transaction_data.get('transaction_df', pd.DataFrame())
            else:
                transaction_df = transaction_data
            
            if isinstance(holding_data, dict):
                holding_df = holding_data.get('holding_df', pd.DataFrame())
            else:
                holding_df = holding_data
            
            if isinstance(suitability_data, dict):
                suitability_df = suitability_data.get('suitability_df', pd.DataFrame())
            else:
                suitability_df = suitability_data
            
            print(f"✅ データロード完了:")
            print(f"  - 約定データ: {transaction_df.shape if hasattr(transaction_df, 'shape') else 'N/A'}")
            print(f"  - 保有明細: {holding_df.shape if hasattr(holding_df, 'shape') else 'N/A'}")
            print(f"  - 適合性判定: {suitability_df.shape if hasattr(suitability_df, 'shape') else 'N/A'}")
            
            # データの妥当性チェック
            if transaction_df.empty:
                print("❌ 約定データが空です")
                return None
            
            return {
                'transaction_df': transaction_df,
                'holding_df': holding_df,
                'suitability_df': suitability_df,
                'base_dates_info': base_dates_info
            }
            
        except Exception as e:
            print(f"❌ データロードエラー: {e}")
            return None

# =============================================================================
# 基準年月ベース特徴量エンジニアクラス
# =============================================================================

class BaselineFeatureEngineer:
    """基準年月ベースの特徴量エンジニアリング"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
        self.label_encoders = {}
    
    def create_baseline_features(self, integrated_data):
        """基準年月ベースの特徴量生成"""
        print("🔧 基準年月ベースの特徴量生成中...")
        
        try:
            transaction_df = integrated_data['transaction_df']
            base_dates_info = integrated_data['base_dates_info']
            
            # 基準年月の取得
            base_dates = self._extract_base_dates(base_dates_info)
            print(f"📅 基準年月数: {len(base_dates)}")
            
            # 各基準年月での特徴量生成
            all_features = []
            
            for i, base_date in enumerate(base_dates):
                print(f"  📊 基準年月 {i+1}/{len(base_dates)}: {base_date}")
                
                # その時点での特徴量を生成
                period_features = self._create_features_at_point(
                    transaction_df, base_date, f"period_{i+1}"
                )
                
                if not period_features.empty:
                    all_features.append(period_features)
                    print(f"    ✅ 特徴量生成完了: {period_features.shape}")
                else:
                    print(f"    ⚠️ 特徴量生成失敗")
            
            if not all_features:
                print("❌ 特徴量生成に失敗しました")
                return None
            
            # 全期間の特徴量を結合
            final_features = pd.concat(all_features, ignore_index=True)
            print(f"✅ 最終特徴量生成完了: {final_features.shape}")
            
            return final_features
            
        except Exception as e:
            print(f"❌ 特徴量生成エラー: {e}")
            return None
    
    def _extract_base_dates(self, base_dates_info):
        """基準年月の抽出"""
        if isinstance(base_dates_info, dict) and 'base_dates' in base_dates_info:
            return base_dates_info['base_dates']
        else:
            # デフォルトの基準年月を生成
            print("    ⚠️ 基準年月情報が見つからないため、デフォルト値を使用")
            return ['2020-01-01', '2020-02-01', '2020-03-01', 
                   '2020-04-01', '2020-05-01', '2020-06-01']
    
    def _create_features_at_point(self, transaction_df, base_date, period_name):
        """特定時点での特徴量生成"""
        try:
            # 基準年月より過去の取引のみ抽出
            past_transactions = transaction_df[
                pd.to_datetime(transaction_df['取引日']) < pd.to_datetime(base_date)
            ].copy()
            
            if past_transactions.empty:
                print(f"    ⚠️ 過去取引データなし: {base_date}")
                return pd.DataFrame()
            
            # 基本顧客情報特徴量
            customer_features = self._create_customer_features(past_transactions, period_name)
            
            # 取引基本特徴量
            transaction_features = self._create_transaction_features(past_transactions, period_name)
            
            # 時系列基本特徴量
            temporal_features = self._create_temporal_features(past_transactions, period_name)
            
            # 特徴量の結合
            features = self._integrate_features(
                customer_features, transaction_features, temporal_features, period_name
            )
            
            return features
            
        except Exception as e:
            print(f"    ❌ 特徴量生成エラー: {e}")
            return pd.DataFrame()
    
    def _create_customer_features(self, transaction_df, period_name):
        """基本顧客情報特徴量"""
        try:
            # 顧客IDの特定
            customer_id_col = None
            for col in transaction_df.columns:
                if '顧客' in col and 'ID' in col:
                    customer_id_col = col
                    break
            
            if customer_id_col is None:
                return pd.DataFrame()
            
            # 顧客ごとの基本統計
            customer_features = transaction_df.groupby(customer_id_col).agg({
                customer_id_col: 'count'  # 取引回数
            }).rename(columns={customer_id_col: f'{period_name}_取引回数'})
            
            # 住所コードのエンコーディング
            if '住所コード' in transaction_df.columns:
                le = LabelEncoder()
                transaction_df['住所コード_encoded'] = le.fit_transform(
                    transaction_df['住所コード'].fillna('unknown')
                )
                self.label_encoders[f'{period_name}_住所コード'] = le
                
                # 顧客ごとの主要住所コード
                addr_features = transaction_df.groupby(customer_id_col)['住所コード_encoded'].agg([
                    'mean', 'std', 'count'
                ]).rename(columns={
                    'mean': f'{period_name}_住所コード_mean',
                    'std': f'{period_name}_住所コード_std',
                    'count': f'{period_name}_住所コード_count'
                })
                
                customer_features = customer_features.join(addr_features)
            
            return customer_features.reset_index()
            
        except Exception as e:
            print(f"    ❌ 顧客特徴量生成エラー: {e}")
            return pd.DataFrame()
    
    def _create_transaction_features(self, transaction_df, period_name):
        """取引基本特徴量"""
        try:
            # 顧客IDの特定
            customer_id_col = None
            for col in transaction_df.columns:
                if '顧客' in col and 'ID' in col:
                    customer_id_col = col
                    break
            
            if customer_id_col is None:
                return pd.DataFrame()
            
            # 数値カラムの動的特定
            numeric_columns = []
            for col in ['取得価額', '売却価額', '売却損益', '償還価額', '償還損益', 
                       '取引数量', '取得単価', '売却単価']:
                if col in transaction_df.columns:
                    numeric_columns.append(col)
            
            if not numeric_columns:
                print(f"    ⚠️ 数値カラムが見つかりません")
                return pd.DataFrame()
            
            # 顧客ごとの取引集約
            agg_dict = {}
            for col in numeric_columns:
                agg_dict[col] = ['mean', 'sum', 'count', 'std']
            
            transaction_features = transaction_df.groupby(customer_id_col).agg(agg_dict)
            
            # カラム名の整理
            transaction_features.columns = [
                f'{period_name}_{col[0]}_{col[1]}' for col in transaction_features.columns
            ]
            
            # 派生特徴量
            if '取得価額' in numeric_columns:
                transaction_features[f'{period_name}_取得価額_avg'] = (
                    transaction_features[f'{period_name}_取得価額_sum'] / 
                    transaction_features[f'{period_name}_取得価額_count']
                )
            
            if '取得価額' in numeric_columns and '取得単価' in numeric_columns:
                transaction_features[f'{period_name}_損益率'] = (
                    transaction_features[f'{period_name}_取得価額_sum'] / 
                    transaction_features[f'{period_name}_取得単価_sum']
                )
            
            return transaction_features.reset_index()
            
        except Exception as e:
            print(f"    ❌ 取引特徴量生成エラー: {e}")
            return pd.DataFrame()
    
    def _create_temporal_features(self, transaction_df, period_name):
        """時系列基本特徴量"""
        try:
            # 顧客IDの特定
            customer_id_col = None
            for col in transaction_df.columns:
                if '顧客' in col and 'ID' in col:
                    customer_id_col = col
                    break
            
            if customer_id_col is None:
                return pd.DataFrame()
            
            # 取引日の時系列特徴量
            if '取引日' in transaction_df.columns:
                transaction_df['取引日'] = pd.to_datetime(transaction_df['取引日'])
                transaction_df['取引日_year'] = transaction_df['取引日'].dt.year
                transaction_df['取引日_month'] = transaction_df['取引日'].dt.month
                transaction_df['取引日_day'] = transaction_df['取引日'].dt.day
                
                # 時系列集約
                temporal_features = transaction_df.groupby(customer_id_col).agg({
                    '取引日': ['count', 'min', 'max'],
                    '取引日_year': ['mean', 'std'],
                    '取引日_month': ['mean', 'std'],
                    '取引日_day': ['mean', 'std']
                })
                
                # カラム名の整理
                temporal_features.columns = [
                    f'{period_name}_{col[0]}_{col[1]}' for col in temporal_features.columns
                ]
                
                return temporal_features.reset_index()
            
            return pd.DataFrame()
            
        except Exception as e:
            print(f"    ❌ 時系列特徴量生成エラー: {e}")
            return pd.DataFrame()
    
    def _integrate_features(self, customer_features, transaction_features, temporal_features, period_name):
        """特徴量の統合"""
        try:
            feature_dfs = []
            
            # 基本データフレームの選択
            base_df = customer_features if not customer_features.empty else transaction_features
            
            if base_df.empty:
                return pd.DataFrame()
            
            # 顧客ID列の特定
            customer_id_col = None
            for col in base_df.columns:
                if '顧客' in col and 'ID' in col:
                    customer_id_col = col
                    break
            
            if customer_id_col is None:
                return base_df
            
            # 取引特徴量の結合
            if not transaction_features.empty:
                base_df = base_df.merge(
                    transaction_features,
                    on=customer_id_col,
                    how='left',
                    suffixes=('', '_trans')
                )
            
            # 時系列特徴量の結合
            if not temporal_features.empty:
                base_df = base_df.merge(
                    temporal_features,
                    on=customer_id_col,
                    how='left',
                    suffixes=('', '_temp')
                )
            
            return base_df
            
        except Exception as e:
            print(f"    ❌ 特徴量統合エラー: {e}")
            return pd.DataFrame()

# =============================================================================
# 生データからの目的変数生成クラス
# =============================================================================

class TargetVariableGenerator:
    """生データからの目的変数生成"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def generate_targets_from_raw_data(self, integrated_data, features_df):
        """約定データから目的変数を生成"""
        print("🎯 生データからの目的変数生成中...")
        
        try:
            transaction_df = integrated_data['transaction_df']
            base_dates_info = integrated_data['base_dates_info']
            
            # 基準年月の取得
            base_dates = self._extract_base_dates(base_dates_info)
            
            # 各基準年月での目的変数生成
            all_targets = []
            
            for i, base_date in enumerate(base_dates):
                print(f"  📊 基準年月 {i+1}/{len(base_dates)}: {base_date}")
                
                # その時点での目的変数を生成
                period_targets = self._generate_targets_at_point(
                    transaction_df, base_date, f"period_{i+1}"
                )
                
                if not period_targets.empty:
                    all_targets.append(period_targets)
                    print(f"    ✅ 目的変数生成完了: {period_targets.shape}")
                else:
                    print(f"    ⚠️ 目的変数生成失敗")
            
            if not all_targets:
                print("❌ 目的変数生成に失敗しました")
                return None
            
            # 全期間の目的変数を結合
            final_targets = pd.concat(all_targets, ignore_index=True)
            print(f"✅ 最終目的変数生成完了: {final_targets.shape}")
            
            return final_targets
            
        except Exception as e:
            print(f"❌ 目的変数生成エラー: {e}")
            return None
    
    def _extract_base_dates(self, base_dates_info):
        """基準年月の抽出"""
        if 'base_dates' in base_dates_info:
            return base_dates_info['base_dates']
        else:
            return ['2020-01-01', '2020-02-01', '2020-03-01', 
                   '2020-04-01', '2020-05-01', '2020-06-01']
    
    def _generate_targets_at_point(self, transaction_df, base_date, period_name):
        """特定時点での目的変数生成"""
        try:
            base_date = pd.to_datetime(base_date)
            
            # 基準年月より過去の取引のみ抽出
            past_transactions = transaction_df[
                pd.to_datetime(transaction_df['取引日']) < base_date
            ].copy()
            
            if past_transactions.empty:
                return pd.DataFrame()
            
            # 顧客IDの特定
            customer_id_col = None
            for col in past_transactions.columns:
                if '顧客' in col and 'ID' in col:
                    customer_id_col = col
                    break
            
            if customer_id_col is None:
                return pd.DataFrame()
            
            # 翌月・翌々月の取引を確認
            next_month = base_date + pd.DateOffset(months=1)
            next_next_month = base_date + pd.DateOffset(months=2)
            
            # 翌月の購入・売却
            next_month_transactions = transaction_df[
                (pd.to_datetime(transaction_df['取引日']) >= next_month) &
                (pd.to_datetime(transaction_df['取引日']) < next_month + pd.DateOffset(months=1))
            ]
            
            # 翌々月の売却
            next_next_month_transactions = transaction_df[
                (pd.to_datetime(transaction_df['取引日']) >= next_next_month) &
                (pd.to_datetime(transaction_df['取引日']) < next_next_month + pd.DateOffset(months=1))
            ]
            
            # 目的変数の生成
            targets = past_transactions.groupby(customer_id_col).size().reset_index(name='temp_count')
            
            # 購入目的変数（翌月に購入があるか）
            # 取引コードを文字列に変換してから検索
            next_month_transactions['取引コード_str'] = next_month_transactions['取引コード'].astype(str)
            
            # デバッグ: 取引コードの詳細確認
            print(f"      - 翌月取引コード種類: {sorted(next_month_transactions['取引コード_str'].unique())}")
            print(f"      - 翌月取引件数: {len(next_month_transactions)}")
            
            # 購入判定: 取引コードが1,2,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100以外
            purchase_codes = ['1', '2', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94', '95', '96', '97', '98', '99', '100']
            purchase_customers = next_month_transactions[
                next_month_transactions['取引コード_str'].isin(purchase_codes)
            ][customer_id_col].unique()
            
            targets[f'{period_name}_y_purchase'] = targets[customer_id_col].isin(purchase_customers).astype(int)
            
            # 売却目的変数（翌月または翌々月に売却があるか）
            next_next_month_transactions['取引コード_str'] = next_next_month_transactions['取引コード'].astype(str)
            
            print(f"      - 翌々月取引コード種類: {sorted(next_next_month_transactions['取引コード_str'].unique())}")
            print(f"      - 翌々月取引件数: {len(next_next_month_transactions)}")
            
            # 売却判定: 取引コードが3,4
            sale_codes = ['3', '4']
            sale_customers = pd.concat([
                next_month_transactions[
                    next_month_transactions['取引コード_str'].isin(sale_codes)
                ][customer_id_col],
                next_next_month_transactions[
                    next_next_month_transactions['取引コード_str'].isin(sale_codes)
                ][customer_id_col]
            ]).unique()
            
            targets[f'{period_name}_y_sale'] = targets[customer_id_col].isin(sale_customers).astype(int)
            
            # 目的変数のNaNチェックと修正
            targets[f'{period_name}_y_purchase'] = targets[f'{period_name}_y_purchase'].fillna(0)
            targets[f'{period_name}_y_sale'] = targets[f'{period_name}_y_sale'].fillna(0)
            
            # デバッグ: 取引コードの確認
            print(f"      - 購入顧客数: {len(purchase_customers)}")
            print(f"      - 売却顧客数: {len(sale_customers)}")
            print(f"      - 対象顧客数: {len(targets)}")
            
            # 不要な列を削除
            targets = targets.drop('temp_count', axis=1)
            
            # デバッグ情報の表示
            print(f"      - 購入顧客数: {len(purchase_customers)}")
            print(f"      - 売却顧客数: {len(sale_customers)}")
            print(f"      - 対象顧客数: {len(targets)}")
            
            return targets
            
        except Exception as e:
            print(f"    ❌ 目的変数生成エラー: {e}")
            return pd.DataFrame()

# =============================================================================
# ベースラインモデルビルダークラス
# =============================================================================

class BaselineModelBuilder:
    """ベースラインモデルの構築"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def build_baseline_models(self, features_df, targets_df):
        """ベースラインモデルの構築"""
        print("🏗️ ベースラインモデルの構築中...")
        
        try:
            # 特徴量と目的変数の結合
            combined_df = self._combine_features_and_targets(features_df, targets_df)
            
            if combined_df.empty:
                print("❌ 特徴量と目的変数の結合に失敗しました")
                return None
            
            # 購入モデルと売却モデルの構築
            models = {}
            
            # 購入モデル
            purchase_model = self._build_single_model(
                combined_df, 'purchase', 'y_purchase'
            )
            if purchase_model:
                models['purchase'] = purchase_model
            
            # 売却モデル
            sale_model = self._build_single_model(
                combined_df, 'sale', 'y_sale'
            )
            if sale_model:
                models['sale'] = sale_model
            
            if not models:
                print("❌ モデル構築に失敗しました")
                return None
            
            print(f"✅ モデル構築完了: {len(models)}個")
            return models
            
        except Exception as e:
            print(f"❌ モデル構築エラー: {e}")
            return None
    
    def _combine_features_and_targets(self, features_df, targets_df):
        """特徴量と目的変数の結合"""
        try:
            # 顧客ID列の特定
            customer_id_col = None
            for col in features_df.columns:
                if '顧客' in col and 'ID' in col:
                    customer_id_col = col
                    break
            
            if customer_id_col is None:
                return pd.DataFrame()
            
            # 結合
            combined_df = features_df.merge(
                targets_df,
                on=customer_id_col,
                how='inner'
            )
            
            print(f"✅ 特徴量・目的変数結合完了: {combined_df.shape}")
            return combined_df
            
        except Exception as e:
            print(f"❌ 結合エラー: {e}")
            return pd.DataFrame()
    
    def _build_single_model(self, combined_df, model_type, target_pattern):
        """単一モデルの構築"""
        try:
            print(f"  🔧 {model_type}モデルの構築中...")
            
            # 目的変数列の特定
            target_cols = [col for col in combined_df.columns if target_pattern in col]
            
            if not target_cols:
                print(f"    ❌ 目的変数列が見つかりません: {target_pattern}")
                return None
            
            # 最初の目的変数を使用
            target_col = target_cols[0]
            
            # 特徴量と目的変数の準備
            feature_cols = [col for col in combined_df.columns 
                          if col not in target_cols and '顧客ID' not in col]
            
            X = combined_df[feature_cols].fillna(0)
            y = combined_df[target_col]
            
            # 目的変数のNaN処理
            if y.isna().any():
                print(f"    ⚠️ 目的変数にNaNが含まれています: {y.isna().sum()}件")
                # NaNを含む行を除外
                valid_mask = ~y.isna()
                X = X[valid_mask]
                y = y[valid_mask]
                print(f"    - NaN除外後のデータサイズ: {X.shape}")
            
            if len(y) == 0:
                print(f"    ❌ 有効なデータがありません")
                return None
            
            # 数値以外の列を除外
            X = X.select_dtypes(include=[np.number])
            
            if X.empty:
                print(f"    ❌ 数値特徴量がありません")
                return None
            
            # 無限大値と異常値の処理
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.fillna(0)
            
            # 異常に大きな値のクリッピング
            for col in X.columns:
                if X[col].dtype in ['float64', 'int64']:
                    q99 = X[col].quantile(0.99)
                    q01 = X[col].quantile(0.01)
                    X[col] = X[col].clip(lower=q01, upper=q99)
            
            print(f"    - 特徴量クリーニング完了")
            
            print(f"    - 特徴量数: {X.shape[1]}")
            print(f"    - データサイズ: {X.shape}")
            
            # データ分割
            # 正例が少ない場合の処理
            if y.sum() < 10:
                print(f"    ⚠️ 正例が少なすぎます: {y.sum()}件")
                if y.sum() == 0:
                    print(f"    ❌ 正例が0件のため、モデル構築をスキップ")
                    return None
                # 層別サンプリングを無効化
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
                )
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y
                )
            
            # 特徴量の標準化
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # モデルの学習
            model = LogisticRegression(**Config.MODEL_PARAMS)
            model.fit(X_train_scaled, y_train)
            
            # 予測
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # 閾値最適化
            optimal_threshold = self._optimize_threshold(y_test, y_pred_proba)
            y_pred = (y_pred_proba >= optimal_threshold).astype(int)
            
            # 評価
            auc = roc_auc_score(y_test, y_pred_proba)
            
            # 特徴量重要度
            feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': np.abs(model.coef_[0])
            }).sort_values('importance', ascending=False)
            
            # 結果の記録
            result = {
                'model': model,
                'scaler': scaler,
                'auc': auc,
                'optimal_threshold': optimal_threshold,
                'classification_report': classification_report(y_test, y_pred),
                'feature_importance': feature_importance,
                'model_type': model_type,
                'feature_names': list(X.columns)
            }
            
            print(f"    ✅ {model_type}モデル構築完了: AUC = {auc:.4f}")
            print(f"      - 特徴量数: {X.shape[1]}")
            print(f"      - データサイズ: {X.shape}")
            
            return result
            
        except Exception as e:
            print(f"    ❌ {model_type}モデル構築エラー: {e}")
            return None
    
    def _optimize_threshold(self, y_true, y_pred_proba):
        """最適閾値の探索"""
        from sklearn.metrics import precision_recall_curve, f1_score
        
        # Precision-Recall曲線から最適閾値を探索
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        # F1スコアが最大となる閾値を探索
        f1_scores = []
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            f1 = f1_score(y_true, y_pred)
            f1_scores.append(f1)
        
        # F1スコアが最大の閾値を選択
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        
        print(f"        - 最適閾値: {optimal_threshold:.4f} (F1: {f1_scores[optimal_idx]:.4f})")
        
        return optimal_threshold

# =============================================================================
# データ保存クラス
# =============================================================================

class DataSaver:
    """データ保存クラス"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def save_baseline_results(self, features_df, models, targets_df):
        """ベースライン結果の保存"""
        print("💾 ベースライン結果の保存中...")
        
        try:
            # 特徴量の保存
            features_path = os.path.join(self.experiment_path, Config.BASELINE_FEATURES_PKL)
            features_df.to_pickle(features_path)
            print(f"✅ 特徴量保存: {features_path}")
            
            # モデルの保存
            models_path = os.path.join(self.experiment_path, Config.BASELINE_MODELS_PKL)
            with open(models_path, 'wb') as f:
                pickle.dump(models, f)
            print(f"✅ モデル保存: {models_path}")
            
            # 目的変数の保存
            targets_path = os.path.join(self.experiment_path, '02_baseline_targets.pkl')
            targets_df.to_pickle(targets_path)
            print(f"✅ 目的変数保存: {targets_path}")
            
            # サマリーの作成と保存
            summary = self._create_baseline_summary(features_df, models, targets_df)
            summary_path = os.path.join(self.experiment_path, Config.BASELINE_SUMMARY_PKL)
            with open(summary_path, 'wb') as f:
                pickle.dump(summary, f)
            print(f"✅ サマリー保存: {summary_path}")
            
            # 詳細レポートの作成
            self.create_detailed_report(features_df, models, targets_df)
            
            return True
            
        except Exception as e:
            print(f"❌ 保存エラー: {e}")
            return False
    
    def _create_baseline_summary(self, features_df, models, targets_df):
        """ベースラインサマリーの作成"""
        summary = {
            'timestamp': datetime.now(Config.TIMEZONE).isoformat(),
            'step': 'Step2_Baseline_Feature_Engineering',
            'data_overview': {
                'features_shape': features_df.shape,
                'targets_shape': targets_df.shape,
                'model_count': len(models)
            },
            'model_performance': {},
            'feature_stats': {
                'feature_count': features_df.shape[1],
                'numeric_features': len(features_df.select_dtypes(include=[np.number]).columns),
                'categorical_features': len(features_df.select_dtypes(include=['object']).columns)
            }
        }
        
        # ターゲット変数統計
        target_cols = [col for col in targets_df.columns if 'y_' in col]
        target_statistics = {}
        for col in target_cols:
            target_statistics[col] = {
                'total_count': len(targets_df),
                'positive_count': targets_df[col].sum(),
                'positive_rate': targets_df[col].mean()
            }
        summary['target_statistics'] = target_statistics
        
        # モデル性能の記録
        for model_name, model_result in models.items():
            if isinstance(model_result, dict) and 'auc' in model_result:
                summary['model_performance'][model_name] = {
                    'auc': model_result['auc'],
                    'optimal_threshold': model_result.get('optimal_threshold', 'N/A'),
                    'model_type': model_result.get('model_type', 'unknown')
                }
        
        return summary
    
    def create_detailed_report(self, features_df, models, targets_df):
        """詳細レポートの作成"""
        print("📝 詳細レポートの作成中...")
        
        report_content = []
        report_content.append("=" * 80)
        report_content.append("Code5 Step2: Baseline特徴量エンジニアリング 詳細レポート")
        report_content.append("=" * 80)
        report_content.append(f"📅 作成日時: {datetime.now(Config.TIMEZONE).strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")
        report_content.append("")
        
        # 1. 実行概要
        report_content.append("## 1. 実行概要")
        report_content.append("")
        report_content.append("### 1.1 処理内容")
        report_content.append("- 基準年月ベースの特徴量生成")
        report_content.append("- 生データからの目的変数生成")
        report_content.append("- ベースラインモデルの構築")
        report_content.append("- 購入・売却予測の分離")
        report_content.append("")
        
        # 2. データ概要
        report_content.append("## 2. データ概要")
        report_content.append("")
        report_content.append("### 2.1 特徴量統計")
        report_content.append(f"**特徴量データ**:")
        report_content.append(f"- データサイズ: {features_df.shape}")
        report_content.append(f"- 特徴量数: {features_df.shape[1]}")
        report_content.append(f"- 数値特徴量: {len(features_df.select_dtypes(include=[np.number]).columns)}")
        report_content.append(f"- カテゴリ特徴量: {len(features_df.select_dtypes(include=['object']).columns)}")
        report_content.append("")
        
        # 3. ターゲット変数分析
        report_content.append("## 3. ターゲット変数分析")
        report_content.append("")
        target_cols = [col for col in targets_df.columns if 'y_' in col]
        for col in target_cols:
            total_count = len(targets_df)
            positive_count = targets_df[col].sum()
            positive_rate = targets_df[col].mean()
            report_content.append(f"### 3.1 {col}")
            report_content.append(f"- 総件数: {total_count:,}件")
            report_content.append(f"- 正例件数: {positive_count:,}件")
            report_content.append(f"- 正例率: {positive_rate:.3f} ({positive_rate*100:.1f}%)")
            report_content.append("")
        
        # 4. モデル性能
        report_content.append("## 4. モデル性能")
        report_content.append("")
        for model_name, model_result in models.items():
            if isinstance(model_result, dict) and 'auc' in model_result:
                auc = model_result['auc']
                feature_count = len(model_result.get('feature_names', []))
                optimal_threshold = model_result.get('optimal_threshold', 'N/A')
                report_content.append(f"### 4.1 {model_name}モデル")
                report_content.append(f"- AUC: {auc:.4f}")
                report_content.append(f"- 特徴量数: {feature_count}")
                report_content.append(f"- 最適閾値: {optimal_threshold}")
                
                # 特徴量重要度の表示
                if 'feature_importance' in model_result and model_result['feature_importance'] is not None:
                    importance_df = model_result['feature_importance']
                    if not importance_df.empty:
                        report_content.append("")
                        report_content.append("**特徴量重要度 TOP 10:**")
                        for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
                            report_content.append(f"{i+1:2d}. {row['feature']}: {row['importance']:.4f}")
                
                if 'classification_report' in model_result:
                    report_content.append("")
                    report_content.append("**分類レポート:**")
                    report_content.append("```")
                    report_content.append(model_result['classification_report'])
                    report_content.append("```")
                report_content.append("")
        
        # 5. 技術仕様
        report_content.append("## 5. 技術仕様")
        report_content.append("")
        report_content.append("### 5.1 実行環境")
        report_content.append("- 実行環境: Google Colaboratory")
        report_content.append("- Python: 3.8+")
        report_content.append("- 主要ライブラリ: pandas, numpy, scikit-learn")
        report_content.append("")
        report_content.append("### 5.2 データリーク防止")
        report_content.append("- 基準年月による厳格な時間制限")
        report_content.append("- 生データからの目的変数生成")
        report_content.append("- 過去データのみを使用した特徴量生成")
        report_content.append("")
        
        # 6. 次のステップ
        report_content.append("## 6. 次のステップ")
        report_content.append("")
        report_content.append("### 6.1 拡張特徴量生成（Step3）")
        report_content.append("- 保有資産特徴量の追加")
        report_content.append("- 取引行動特徴量の追加")
        report_content.append("- 商品・ポートフォリオ特徴量の追加")
        report_content.append("")
        report_content.append("### 6.2 高度特徴量生成（Step4）")
        report_content.append("- 市場環境特徴量の追加")
        report_content.append("- 時系列・季節性特徴量の追加")
        report_content.append("- 複合特徴量の生成")
        
        # レポートの保存
        report_path = os.path.join(self.experiment_path, Config.BASELINE_REPORT_TXT)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_content))
        
        print(f"✅ 詳細レポート保存: {report_path}")
        
        # サマリー情報の表示
        summary = self._create_baseline_summary(features_df, models, targets_df)
        
        # レポートの表示
        print("\n" + "=" * 80)
        print("📊 ベースライン結果サマリー")
        print("=" * 80)
        
        if 'model_performance' in summary:
            print("\n🏆 モデル性能:")
            for model_name, performance in summary['model_performance'].items():
                auc = performance.get('auc', 'N/A')
                threshold = performance.get('optimal_threshold', 'N/A')
                print(f"  - {model_name}: AUC = {auc}, 最適閾値 = {threshold}")
        
        if 'feature_stats' in summary:
            print(f"\n📊 特徴量統計:")
            print(f"  - 総特徴量数: {summary['feature_stats']['feature_count']}")
            print(f"  - 数値特徴量: {summary['feature_stats']['numeric_features']}")
            print(f"  - カテゴリ特徴量: {summary['feature_stats']['categorical_features']}")
        
        if 'target_statistics' in summary:
            print(f"\n🎯 ターゲット変数統計:")
            for target_name, stats in summary['target_statistics'].items():
                print(f"  - {target_name}: 正例率 = {stats['positive_rate']:.3f}")

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print_experiment_header("Step2: Baseline特徴量エンジニアリング（完全再設計版）")
    
    try:
        # 1. 実験環境の初期化
        experiment_path = initialize_experiment()
        
        # 2. データのロード
        data_loader = DataLoader(experiment_path)
        integrated_data = data_loader.load_integrated_data()
        
        if integrated_data is None:
            raise ValueError("統合データのロードに失敗しました")
        
        # 3. 基準年月ベースの特徴量生成
        feature_engineer = BaselineFeatureEngineer(experiment_path)
        baseline_features = feature_engineer.create_baseline_features(integrated_data)
        
        if baseline_features is None:
            raise ValueError("基準年月ベースの特徴量生成に失敗しました")
        
        # 4. 生データからの目的変数生成
        target_generator = TargetVariableGenerator(experiment_path)
        baseline_targets = target_generator.generate_targets_from_raw_data(integrated_data, baseline_features)
        
        if baseline_targets is None:
            raise ValueError("生データからの目的変数生成に失敗しました")
        
        # 5. ベースラインモデルの構築
        model_builder = BaselineModelBuilder(experiment_path)
        baseline_models = model_builder.build_baseline_models(baseline_features, baseline_targets)
        
        if baseline_models is None:
            raise ValueError("ベースラインモデルの構築に失敗しました")
        
        # 6. 結果の保存
        data_saver = DataSaver(experiment_path)
        save_success = data_saver.save_baseline_results(baseline_features, baseline_models, baseline_targets)
        
        if not save_success:
            raise ValueError("結果の保存に失敗しました")
        
        print_experiment_footer("Step2: Baseline特徴量エンジニアリング（完全再設計版）", True)
        
    except Exception as e:
        print(f"❌ Step2実行エラー: {e}")
        print_experiment_footer("Step2: Baseline特徴量エンジニアリング（完全再設計版）", False)
        raise

if __name__ == "__main__":
    main()
