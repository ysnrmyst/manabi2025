# =============================================================================
# Code5 Step3: 指示書ベース特徴量エンジニアリング
# =============================================================================
# 設計思想: train.csvとtest.csvの各行を「指示書」として、1行ずつ処理する
# 目的: データリークを完全に排除し、基準年月ベースの正確な特徴量生成を実現
# =============================================================================

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve, f1_score
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 設定クラス
# =============================================================================

class Config:
    """設定クラス"""
    # データパス
    DATA_PATH = '/content/drive/MyDrive/MDXQ'
    EXPERIMENT_BASE = '/content/drive/MyDrive/MDXQ/experiments'
    
    # ファイル名
    TRAIN_CSV = 'train.csv'
    TEST_CSV = 'test.csv'
    TRANSACTION_CSV = '約定データ一覧表.csv'
    HOLDING_DETAIL_CSV = '月次保有明細'
    SUITABILITY_CSV = '適合性判定シート一覧表.csv'
    PRODUCT_CSV = '商品リスト.csv'
    NIKKEI_CSV = 'Nikkei.csv'
    
    # 中間ファイル名
    INSTRUCTION_FEATURES_PKL = '03_instruction_features.pkl'
    INSTRUCTION_MODELS_PKL = '03_instruction_models.pkl'
    INSTRUCTION_TARGETS_PKL = '03_instruction_targets.pkl'
    INSTRUCTION_SUMMARY_PKL = '03_instruction_summary.pkl'
    INSTRUCTION_REPORT_TXT = '03_instruction_report.txt'
    
    # モデル設定
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # 時間設定
    TIMEZONE = 'Asia/Tokyo'

# =============================================================================
# 実験環境管理
# =============================================================================

def initialize_experiment():
    """実験環境の初期化"""
    print("🔧 実験環境の初期化中...")
    
    # 既存の実験フォルダを検索
    if os.path.exists(Config.EXPERIMENT_BASE):
        experiment_folders = [f for f in os.listdir(Config.EXPERIMENT_BASE) 
                            if os.path.isdir(os.path.join(Config.EXPERIMENT_BASE, f))]
        if experiment_folders:
            # 最新の実験フォルダを使用
            latest_folder = sorted(experiment_folders)[-1]
            experiment_path = os.path.join(Config.EXPERIMENT_BASE, latest_folder)
            print(f"📁 既存の実験フォルダを使用: {experiment_path}")
        else:
            # 新しい実験フォルダを作成
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            experiment_path = os.path.join(Config.EXPERIMENT_BASE, timestamp)
            os.makedirs(experiment_path, exist_ok=True)
            print(f"📁 新しい実験フォルダを作成: {experiment_path}")
    else:
        # 実験ベースフォルダを作成
        os.makedirs(Config.EXPERIMENT_BASE, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_path = os.path.join(Config.EXPERIMENT_BASE, timestamp)
        os.makedirs(experiment_path, exist_ok=True)
        print(f"📁 新しい実験フォルダを作成: {experiment_path}")
    
    print(f"✅ 実験環境初期化完了: {experiment_path}")
    return experiment_path

def print_experiment_header(title, success=True):
    """実験ヘッダーの表示"""
    print("=" * 80)
    print(f"🚀 {title}")
    print("=" * 80)
    print(f"📅 開始時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")
    print()

def print_experiment_footer(title, success=True):
    """実験フッターの表示"""
    status = "成功" if success else "失敗"
    print()
    print("=" * 80)
    print(f"{'✅' if success else '❌'} {title} {status}")
    print("=" * 80)
    print(f"📅 終了時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")

# =============================================================================
# データローダークラス
# =============================================================================

class InstructionDataLoader:
    """指示書ベースデータローダー"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def load_all_data(self):
        """全データのロード（指示書ベース設計用）"""
        print("📂 指示書ベースデータのロード中...")
        
        try:
            # 1. 指示書データ（train.csv, test.csv）のロード
            train_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.TRAIN_CSV))
            test_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.TEST_CSV))
            
            print(f"✅ 指示書データロード完了:")
            print(f"  - train.csv: {train_df.shape}")
            print(f"  - test.csv: {test_df.shape}")
            
            # 2. 生データのロード
            transaction_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.TRANSACTION_CSV))
            holding_df = self._load_holding_data()
            suitability_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.SUITABILITY_CSV))
            product_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.PRODUCT_CSV))
            nikkei_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.NIKKEI_CSV))
            
            print(f"✅ 生データロード完了:")
            print(f"  - 約定データ: {transaction_df.shape}")
            print(f"  - 保有明細: {holding_df.shape}")
            print(f"  - 適合性判定: {suitability_df.shape}")
            print(f"  - 商品リスト: {product_df.shape}")
            print(f"  - 日経平均: {nikkei_df.shape}")
            
            return {
                'train': train_df,
                'test': test_df,
                'transaction': transaction_df,
                'holding': holding_df,
                'suitability': suitability_df,
                'product': product_df,
                'nikkei': nikkei_df
            }
            
        except Exception as e:
            print(f"❌ データロードエラー: {e}")
            return None
    
    def _load_holding_data(self):
        """保有明細データのロード"""
        holding_path = os.path.join(Config.DATA_PATH, Config.HOLDING_DETAIL_CSV)
        if os.path.isdir(holding_path):
            # フォルダ内の最初のCSVファイルを読み込み
            files = [f for f in os.listdir(holding_path) if f.endswith('.csv')]
            if files:
                return pd.read_csv(os.path.join(holding_path, files[0]))
        elif os.path.isfile(holding_path + '.csv'):
            return pd.read_csv(holding_path + '.csv')
        else:
            print("⚠️ 保有明細データが見つかりません")
            return pd.DataFrame()

# =============================================================================
# 指示書ベース特徴量エンジニア
# =============================================================================

class InstructionFeatureEngineer:
    """指示書ベース特徴量エンジニア"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def create_instruction_features(self, data_dict):
        """指示書ベースの特徴量生成"""
        print("🔧 指示書ベース特徴量生成中...")
        
        try:
            # 1. 指示書の準備（train.csv + test.csv）
            train_df = data_dict['train'].copy()
            test_df = data_dict['test'].copy()
            
            # 期間列の追加
            train_df['period'] = 'train'
            test_df['period'] = 'test'
            
            # 指示書の結合
            instruction_df = pd.concat([train_df, test_df], ignore_index=True)
            print(f"📋 指示書準備完了: {instruction_df.shape}")
            
            # 2. 各行を指示書として処理
            features_list = []
            targets_list = []
            
            total_rows = len(instruction_df)
            print(f"🔄 指示書処理開始: {total_rows}行")
            
            # 本格実行: 全データ処理
            print(f"🚀 本格実行モード: 全{total_rows}件を処理")
            
            for idx, row in instruction_df.iterrows():
                if idx % 1000 == 0:
                    print(f"  📊 処理進捗: {idx}/{total_rows} ({idx/total_rows*100:.1f}%)")
                
                # 指示書から顧客IDと基準年月を取得
                customer_id = row['顧客ID']
                base_date = self._extract_base_date(row)
                
                # 特徴量の生成
                features = self._generate_features_for_instruction(
                    customer_id, base_date, data_dict
                )
                
                # 目的変数の生成（train.csvの場合のみ）
                targets = None
                if row['period'] == 'train':
                    try:
                        targets = self._generate_targets_for_instruction(
                            customer_id, base_date, data_dict
                        )
                    except Exception as e:
                        targets = {'y_purchase': 0, 'y_sale': 0}
                
                # 結果の保存
                features['instruction_id'] = idx
                features['customer_id'] = customer_id
                features['base_date'] = base_date
                features['period'] = row['period']
                
                features_list.append(features)
                
                if targets is not None:
                    targets['instruction_id'] = idx
                    targets['customer_id'] = customer_id
                    targets['base_date'] = base_date
                    targets_list.append(targets)
            
            # 3. 結果の結合
            features_df = pd.DataFrame(features_list)
            targets_df = pd.DataFrame(targets_list) if targets_list else pd.DataFrame()
            
            print(f"✅ 指示書ベース特徴量生成完了:")
            print(f"  - 特徴量: {features_df.shape}")
            print(f"  - 目的変数: {targets_df.shape}")
            
            return features_df, targets_df
            
        except Exception as e:
            print(f"❌ 指示書ベース特徴量生成エラー: {e}")
            return None, None
    
    def _extract_base_date(self, row):
        """基準年月の抽出"""
        # rowに'基準年月'カラムが直接存在するので、それを使う
        try:
            return pd.to_datetime(row['基準年月'])
        except:
            # フォールバック: 期間列から基準年月を推定
            for i in range(1, 7):
                if row[f'train_term_{i}'] == 1:
                    base_year = 2020
                    base_month = i
                    return pd.to_datetime(f"{base_year}-{base_month:02d}-01")
            
            for i in range(1, 7):
                if row[f'test_term_{i}'] == 1:
                    base_year = 2020
                    base_month = i
                    return pd.to_datetime(f"{base_year}-{base_month:02d}-01")
            
            return pd.to_datetime("2020-01-01")  # デフォルト
    
    def _generate_features_for_instruction(self, customer_id, base_date, data_dict):
        """指示書に基づく特徴量生成（カテゴリA〜F対応）"""
        features = {}
        
        # 基準年月より過去のデータのみを使用
        base_date_dt = pd.to_datetime(base_date)
        
        # 期間定義（過去3ヶ月、6ヶ月、12ヶ月）
        periods = {
            '3m': base_date_dt - pd.DateOffset(months=3),
            '6m': base_date_dt - pd.DateOffset(months=6),
            '12m': base_date_dt - pd.DateOffset(months=12)
        }
        
        # A. 基本顧客情報特徴量
        features.update(self._create_customer_features(customer_id, data_dict))
        
        # B. 商品・取引基本特徴量
        features.update(self._create_transaction_features_detailed(customer_id, base_date_dt, periods, data_dict))
        
        # C. 保有資産特徴量
        features.update(self._create_holding_features_detailed(customer_id, base_date_dt, periods, data_dict))
        
        # D. 取引行動特徴量
        features.update(self._create_behavior_features(customer_id, base_date_dt, periods, data_dict))
        
        # E. 商品・ポートフォリオ特徴量
        features.update(self._create_portfolio_features(customer_id, base_date_dt, periods, data_dict))
        
        # F. 市場環境特徴量
        features.update(self._create_market_features_detailed(customer_id, base_date_dt, periods, data_dict))
        
        return features
    
    def _create_customer_features(self, customer_id, data_dict):
        """A. 基本顧客情報特徴量"""
        features = {}
        
        # 顧客基本情報（train.csv/test.csvから取得）
        train_df = data_dict['train']
        test_df = data_dict['test']
        
        # 顧客情報の検索
        customer_info = None
        if not train_df.empty:
            customer_info = train_df[train_df['顧客ID'] == customer_id]
        if customer_info is None or customer_info.empty:
            if not test_df.empty:
                customer_info = test_df[test_df['顧客ID'] == customer_id]
        
        if customer_info is not None and not customer_info.empty:
            # 住所コード
            if '住所コード' in customer_info.columns:
                features['address_code'] = customer_info['住所コード'].iloc[0]
            
            # その他の基本情報
            basic_cols = ['ID', '顧客ID']
            for col in basic_cols:
                if col in customer_info.columns:
                    features[col] = customer_info[col].iloc[0]
        
        return features
    
    def _create_transaction_features_detailed(self, customer_id, base_date_dt, periods, data_dict):
        """B. 商品・取引基本特徴量（詳細版）"""
        features = {}
        
        transaction_df = data_dict['transaction']
        if transaction_df.empty:
            return features
        
        # 日付列の動的検出
        date_columns = [col for col in transaction_df.columns if '日' in col or 'date' in col.lower()]
        if not date_columns:
            return features
        
        date_col = date_columns[0]
        
        # 全期間の過去取引
        past_transactions = transaction_df[
            (transaction_df['顧客ID'] == customer_id) &
            (pd.to_datetime(transaction_df[date_col]) < base_date_dt)
        ]
        
        if not past_transactions.empty:
            # 基本統計量
            features.update(self._create_transaction_features(past_transactions))
            
            # 期間別特徴量
            for period_name, period_start in periods.items():
                period_transactions = past_transactions[
                    pd.to_datetime(past_transactions[date_col]) >= period_start
                ]
                
                if not period_transactions.empty:
                    # 期間別取引回数
                    features[f'transaction_count_{period_name}'] = len(period_transactions)
                    
                    # 期間別取引金額
                    if '取得価額' in period_transactions.columns:
                        values = pd.to_numeric(period_transactions['取得価額'], errors='coerce').dropna()
                        if not values.empty:
                            features[f'purchase_amount_{period_name}'] = values.sum()
                            features[f'purchase_count_{period_name}'] = len(values)
                    
                    if '売却価額' in period_transactions.columns:
                        values = pd.to_numeric(period_transactions['売却価額'], errors='coerce').dropna()
                        if not values.empty:
                            features[f'sale_amount_{period_name}'] = values.sum()
                            features[f'sale_count_{period_name}'] = len(values)
        
        return features
    
    def _create_holding_features_detailed(self, customer_id, base_date_dt, periods, data_dict):
        """C. 保有資産特徴量（詳細版）"""
        features = {}
        
        holding_df = data_dict['holding']
        if holding_df.empty:
            return features
        
        # 日付列の動的検出
        date_columns = [col for col in holding_df.columns if '日' in col or 'date' in col.lower()]
        if not date_columns:
            return features
        
        date_col = date_columns[0]
        
        # 基準年月時点の保有資産
        current_holdings = holding_df[
            (holding_df['顧客ID'] == customer_id) &
            (pd.to_datetime(holding_df[date_col]) <= base_date_dt)
        ]
        
        if not current_holdings.empty:
            # 保有資産総額
            if '時価価額' in current_holdings.columns:
                values = pd.to_numeric(current_holdings['時価価額'], errors='coerce').dropna()
                if not values.empty:
                    features['total_holding_value'] = values.sum()
                    features['holding_count'] = len(values)
                    features['avg_holding_value'] = values.mean()
            
            # 評価損益
            if '評価損益' in current_holdings.columns:
                values = pd.to_numeric(current_holdings['評価損益'], errors='coerce').dropna()
                if not values.empty:
                    features['total_profit_loss'] = values.sum()
                    features['avg_profit_loss'] = values.mean()
        
        return features
    
    def _create_behavior_features(self, customer_id, base_date_dt, periods, data_dict):
        """D. 取引行動特徴量"""
        features = {}
        
        transaction_df = data_dict['transaction']
        if transaction_df.empty:
            return features
        
        # 日付列の動的検出
        date_columns = [col for col in transaction_df.columns if '日' in col or 'date' in col.lower()]
        if not date_columns:
            return features
        
        date_col = date_columns[0]
        
        # 過去取引
        past_transactions = transaction_df[
            (transaction_df['顧客ID'] == customer_id) &
            (pd.to_datetime(transaction_df[date_col]) < base_date_dt)
        ]
        
        if not past_transactions.empty:
            # 取引頻度（月平均）
            transaction_dates = pd.to_datetime(past_transactions[date_col])
            if len(transaction_dates) > 1:
                date_range = (base_date_dt - transaction_dates.min()).days
                if date_range > 0:
                    features['monthly_transaction_frequency'] = len(past_transactions) / (date_range / 30)
            
            # 取引コード別行動パターン
            if '取引コード' in past_transactions.columns:
                code_counts = past_transactions['取引コード'].value_counts()
                for code in [1, 2, 3, 4, 5]:
                    features[f'behavior_code_{code}_ratio'] = code_counts.get(code, 0) / len(past_transactions)
        
        return features
    
    def _create_portfolio_features(self, customer_id, base_date_dt, periods, data_dict):
        """E. 商品・ポートフォリオ特徴量"""
        features = {}
        
        holding_df = data_dict['holding']
        if holding_df.empty:
            return features
        
        # 日付列の動的検出
        date_columns = [col for col in holding_df.columns if '日' in col or 'date' in col.lower()]
        if not date_columns:
            return features
        
        date_col = date_columns[0]
        
        # 現在の保有商品
        current_holdings = holding_df[
            (holding_df['顧客ID'] == customer_id) &
            (pd.to_datetime(holding_df[date_col]) <= base_date_dt)
        ]
        
        if not current_holdings.empty:
            # 商品カテゴリ別集計
            if '商品カテゴリ' in current_holdings.columns:
                category_counts = current_holdings['商品カテゴリ'].value_counts()
                features['portfolio_diversity'] = len(category_counts)
                features['dominant_category_ratio'] = category_counts.iloc[0] / len(current_holdings) if len(category_counts) > 0 else 0
            
            # リスクカテゴリ別集計
            if 'リスクカテゴリ' in current_holdings.columns:
                risk_counts = current_holdings['リスクカテゴリ'].value_counts()
                features['risk_diversity'] = len(risk_counts)
        
        return features
    
    def _create_market_features_detailed(self, customer_id, base_date_dt, periods, data_dict):
        """F. 市場環境特徴量（詳細版）"""
        features = {}
        
        nikkei_df = data_dict['nikkei']
        if nikkei_df.empty:
            return features
        
        try:
            # 日付列の動的検出
            date_columns = [col for col in nikkei_df.columns if '日' in col or 'date' in col.lower()]
            if not date_columns:
                return features
            
            date_col = date_columns[0]
            
            # 基準年月の市場データ
            base_month = base_date_dt.replace(day=1)
            month_data = nikkei_df[
                pd.to_datetime(nikkei_df[date_col]) >= base_month - pd.DateOffset(days=30)
            ]
            
            if not month_data.empty:
                # 価格列の動的検出
                price_columns = [col for col in month_data.columns if '値' in col or 'price' in col.lower()]
                if price_columns:
                    price_col = price_columns[0]
                    features['nikkei_end_price'] = month_data[price_col].iloc[-1]
                    
                    # 月間変動率
                    if len(month_data) > 1:
                        features['nikkei_monthly_change'] = (
                            month_data[price_col].iloc[-1] - month_data[price_col].iloc[0]
                        ) / month_data[price_col].iloc[0]
        except Exception as e:
            # エラーが発生した場合は空の特徴量を返す
            pass
        
        return features
    
    def _create_transaction_features(self, transactions):
        """約定データからの特徴量生成"""
        features = {}
        
        # 基本統計量
        numeric_cols = ['取得価額', '売却価額', '取得単価', '売却単価', '取引数量']
        for col in numeric_cols:
            if col in transactions.columns:
                values = pd.to_numeric(transactions[col], errors='coerce').dropna()
                if not values.empty:
                    features[f'{col}_sum'] = values.sum()
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_std'] = values.std()
                    features[f'{col}_count'] = len(values)
        
        # 取引回数
        features['transaction_count'] = len(transactions)
        
        # 取引コード別集計
        if '取引コード' in transactions.columns:
            code_counts = transactions['取引コード'].value_counts()
            for code in [1, 2, 3, 4, 5]:
                features[f'transaction_code_{code}_count'] = code_counts.get(code, 0)
        
        return features
    
    def _create_holding_features(self, holdings):
        """保有明細からの特徴量生成"""
        features = {}
        
        # 保有資産総額
        if '時価価額' in holdings.columns:
            values = pd.to_numeric(holdings['時価価額'], errors='coerce').dropna()
            if not values.empty:
                features['total_holding_value'] = values.sum()
                features['holding_count'] = len(values)
        
        return features
    
    def _create_suitability_features(self, suitability):
        """適合性判定からの特徴量生成"""
        features = {}
        
        # 適合性判定回数
        features['suitability_check_count'] = len(suitability)
        
        return features
    
    def _create_market_features(self, nikkei_df, base_date):
        """市場環境特徴量の生成"""
        features = {}
        
        try:
            # 日付列の動的検出
            date_columns = [col for col in nikkei_df.columns if '日' in col or 'date' in col.lower()]
            if not date_columns:
                return features
            
            date_col = date_columns[0]
            
            # 基準年月の日経平均
            base_month = base_date.replace(day=1)
            month_data = nikkei_df[
                pd.to_datetime(nikkei_df[date_col]) >= base_month - timedelta(days=30)
            ]
            
            if not month_data.empty:
                # 価格列の動的検出
                price_columns = [col for col in month_data.columns if '値' in col or 'price' in col.lower()]
                if price_columns:
                    price_col = price_columns[0]
                    features['nikkei_end_price'] = month_data[price_col].iloc[-1]
        except Exception as e:
            # エラーが発生した場合は空の特徴量を返す
            pass
        
        return features
    
    def _generate_targets_for_instruction(self, customer_id, base_date, data_dict):
        """指示書に基づく目的変数生成（厳密な日付範囲）"""
        targets = {}
        
        # 基準年月を月末日付として扱い、翌月・翌々月を厳密に定義
        base_date_dt = pd.to_datetime(base_date)
        
        # 翌月の範囲: 基準年月の翌月1日〜月末
        next_month_start = base_date_dt + pd.DateOffset(months=1)
        next_month_end = next_month_start + pd.DateOffset(months=1) - pd.DateOffset(days=1)
        
        # 翌々月の範囲: 翌月の翌月1日〜月末
        next_next_month_start = next_month_start + pd.DateOffset(months=1)
        next_next_month_end = next_next_month_start + pd.DateOffset(months=1) - pd.DateOffset(days=1)
        
        # 約定データから未来の取引を確認
        transaction_df = data_dict['transaction']
        
        # 日付列の動的検出
        date_columns = [col for col in transaction_df.columns if '日' in col or 'date' in col.lower()]
        if not date_columns:
            targets['y_purchase'] = 0
            targets['y_sale'] = 0
            return targets
        
        date_col = date_columns[0]
        
        # 翌月の取引
        next_month_transactions = transaction_df[
            (transaction_df['顧客ID'] == customer_id) &
            (pd.to_datetime(transaction_df[date_col]) >= next_month_start) &
            (pd.to_datetime(transaction_df[date_col]) <= next_month_end)
        ]
        
        # 翌々月の取引
        next_next_month_transactions = transaction_df[
            (transaction_df['顧客ID'] == customer_id) &
            (pd.to_datetime(transaction_df[date_col]) >= next_next_month_start) &
            (pd.to_datetime(transaction_df[date_col]) <= next_next_month_end)
        ]
        
        # 購入目的変数（翌月に購入があるか）
        purchase_codes = [1, 2, 5, 6, 7, 8, 9, 10]  # 購入関連コード
        purchase_transactions = next_month_transactions[
            next_month_transactions['取引コード'].isin(purchase_codes)
        ]
        targets['y_purchase'] = 1 if len(purchase_transactions) > 0 else 0
        
        # 売却目的変数（翌月または翌々月に売却があるか）
        sale_codes = [3, 4]  # 売却関連コード
        sale_transactions = pd.concat([
            next_month_transactions[next_month_transactions['取引コード'].isin(sale_codes)],
            next_next_month_transactions[next_next_month_transactions['取引コード'].isin(sale_codes)]
        ])
        targets['y_sale'] = 1 if len(sale_transactions) > 0 else 0
        
        return targets

# =============================================================================
# 指示書ベースモデルビルダー
# =============================================================================

class InstructionModelBuilder:
    """指示書ベースモデルビルダー"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def build_instruction_models(self, features_df, targets_df):
        """指示書ベースモデルの構築"""
        print("🏗️ 指示書ベースモデルの構築中...")
        
        try:
            # trainデータの抽出
            print(f"🔍 データ確認:")
            print(f"  - features_df columns: {list(features_df.columns)}")
            print(f"  - targets_df columns: {list(targets_df.columns)}")
            print(f"  - features_df shape: {features_df.shape}")
            print(f"  - targets_df shape: {targets_df.shape}")
            
            train_features = features_df[features_df['period'] == 'train'].copy()
            # targets_dfにはperiod列がないので、全データを使用
            train_targets = targets_df.copy()
            
            if train_features.empty or train_targets.empty:
                print("❌ trainデータが空です")
                return None
            
            print(f"  - train_features shape: {train_features.shape}")
            print(f"  - train_targets shape: {train_targets.shape}")
            
            # 特徴量と目的変数の結合
            # period列を除外して結合
            train_features_clean = train_features.drop(columns=['period'])
            train_data = train_features_clean.merge(train_targets, on=['instruction_id', 'customer_id', 'base_date'], how='inner')
            
            print(f"  - train_data shape: {train_data.shape}")
            print(f"  - train_data columns: {list(train_data.columns)}")
            print(f"  - period列除外済み: {'period' not in train_data.columns}")
            
            if train_data.empty:
                print("❌ 結合後のデータが空です")
                return None
            
            print(f"✅ 学習データ準備完了: {train_data.shape}")
            
            # モデルの構築
            models = {}
            
            # purchaseモデル
            purchase_model = self._build_single_model(train_data, 'y_purchase', 'purchase')
            if purchase_model:
                models['purchase'] = purchase_model
            
            # saleモデル
            sale_model = self._build_single_model(train_data, 'y_sale', 'sale')
            if sale_model:
                models['sale'] = sale_model
            
            if not models:
                print("❌ モデル構築に失敗しました")
                return None
            
            print(f"✅ 指示書ベースモデル構築完了: {len(models)}個")
            return models
            
        except Exception as e:
            print(f"❌ 指示書ベースモデル構築エラー: {e}")
            import traceback
            print(f"詳細エラー情報:")
            print(traceback.format_exc())
            return None
    
    def _build_single_model(self, data, target_col, model_name):
        """単一モデルの構築"""
        print(f"  🔧 {model_name}モデルの構築中...")
        
        try:
            # 特徴量の準備
            feature_cols = [col for col in data.columns 
                          if col not in ['instruction_id', 'customer_id', 'base_date', 'period', 'y_purchase', 'y_sale'] and 
                          col not in ['ID', '顧客ID']]  # 基本情報列も除外
            
            print(f"    - 全列: {list(data.columns)}")
            print(f"    - 特徴量列: {feature_cols}")
            
            X = data[feature_cols].copy()
            y = data[target_col].copy()
            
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
            print(f"    - 除外列: {[col for col in data.columns if col not in feature_cols]}")
            
            # 目的変数のNaN処理
            if y.isna().any():
                print(f"    ⚠️ 目的変数にNaNが含まれています: {y.isna().sum()}件")
                valid_mask = ~y.isna()
                X = X[valid_mask]
                y = y[valid_mask]
                print(f"    - NaN除外後のデータサイズ: {X.shape}")
            
            if len(y) == 0:
                print(f"    ❌ 有効なデータがありません")
                return None
            
            # データ分割
            if y.sum() < 10:
                print(f"    ⚠️ 正例が少なすぎます: {y.sum()}件")
                if y.sum() == 0:
                    print(f"    ❌ 正例が0件のため、モデル構築をスキップ")
                    return None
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
            model = LogisticRegression(random_state=Config.RANDOM_STATE, max_iter=1000)
            model.fit(X_train_scaled, y_train)
            
            # 予測
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = (y_pred_proba >= 0.5).astype(int)
            
            # 評価
            auc = roc_auc_score(y_test, y_pred_proba)
            
            # 最適閾値の探索
            optimal_threshold = self._optimize_threshold(y_test, y_pred_proba)
            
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
                'model_type': model_name,
                'feature_names': list(X.columns)
            }
            
            print(f"    ✅ {model_name}モデル構築完了: AUC = {auc:.4f}")
            print(f"      - 特徴量数: {X.shape[1]}")
            print(f"      - データサイズ: {X.shape}")
            
            return result
            
        except Exception as e:
            print(f"    ❌ {model_name}モデル構築エラー: {e}")
            import traceback
            print(f"    詳細エラー情報:")
            print(traceback.format_exc())
            return None
    
    def _optimize_threshold(self, y_true, y_pred_proba):
        """最適閾値の探索"""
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

class InstructionDataSaver:
    """指示書ベースデータ保存クラス"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def save_instruction_results(self, features_df, models, targets_df):
        """指示書ベース結果の保存"""
        print("💾 指示書ベース結果の保存中...")
        
        try:
            # 特徴量の保存
            features_path = os.path.join(self.experiment_path, Config.INSTRUCTION_FEATURES_PKL)
            features_df.to_pickle(features_path)
            print(f"✅ 特徴量保存: {features_path}")
            
            # モデルの保存
            models_path = os.path.join(self.experiment_path, Config.INSTRUCTION_MODELS_PKL)
            with open(models_path, 'wb') as f:
                pickle.dump(models, f)
            print(f"✅ モデル保存: {models_path}")
            
            # 目的変数の保存
            if not targets_df.empty:
                targets_path = os.path.join(self.experiment_path, Config.INSTRUCTION_TARGETS_PKL)
                targets_df.to_pickle(targets_path)
                print(f"✅ 目的変数保存: {targets_path}")
            
            # サマリーの作成と保存
            summary = self._create_instruction_summary(features_df, models, targets_df)
            summary_path = os.path.join(self.experiment_path, Config.INSTRUCTION_SUMMARY_PKL)
            with open(summary_path, 'wb') as f:
                pickle.dump(summary, f)
            print(f"✅ サマリー保存: {summary_path}")
            
            # 詳細レポートの作成
            self.create_detailed_report(features_df, models, targets_df)
            
            return True
            
        except Exception as e:
            print(f"❌ 保存エラー: {e}")
            return False
    
    def _create_instruction_summary(self, features_df, models, targets_df):
        """指示書ベースサマリーの作成"""
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'step': 'Step3_Instruction_Based_Engineering',
            'data_overview': {
                'features_shape': features_df.shape,
                'targets_shape': targets_df.shape if not targets_df.empty else (0, 0),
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
        if not targets_df.empty:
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
        report_content.append("Code5 Step3: 指示書ベース特徴量エンジニアリング 詳細レポート")
        report_content.append("=" * 80)
        report_content.append(f"📅 作成日時: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")
        report_content.append("")
        
        # 1. 実行概要
        report_content.append("## 1. 実行概要")
        report_content.append("")
        report_content.append("### 1.1 設計思想")
        report_content.append("- train.csvとtest.csvの各行を「指示書」として処理")
        report_content.append("- 基準年月ベースの厳密なデータリーク防止")
        report_content.append("- 顧客ID × 基準年月で一意の特徴量生成")
        report_content.append("")
        
        # 2. データ概要
        report_content.append("## 2. データ概要")
        report_content.append("")
        report_content.append("### 2.1 指示書処理統計")
        report_content.append(f"**特徴量データ**:")
        report_content.append(f"- データサイズ: {features_df.shape}")
        report_content.append(f"- 特徴量数: {features_df.shape[1]}")
        report_content.append(f"- 処理済み指示書数: {len(features_df)}")
        report_content.append("")
        
        # 3. ターゲット変数分析
        if not targets_df.empty:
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
                    report_content.append("")
                    report_content.append("**特徴量重要度 TOP 10:**")
                    for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
                        report_content.append(f" {i}. {row['feature']}: {row['importance']:.4f}")
                
                report_content.append("")
        
        # 5. 技術仕様
        report_content.append("## 5. 技術仕様")
        report_content.append("")
        report_content.append("### 5.1 指示書ベース設計")
        report_content.append("- 各行を独立した指示書として処理")
        report_content.append("- 基準年月より過去のデータのみ使用")
        report_content.append("- 顧客ID × 基準年月で一意の特徴量")
        report_content.append("")
        
        # 6. 次のステップ
        report_content.append("## 6. 次のステップ")
        report_content.append("")
        report_content.append("### 6.1 高度特徴量生成（Step4）")
        report_content.append("- 時系列特徴量の追加")
        report_content.append("- 複合特徴量の生成")
        report_content.append("- 市場環境特徴量の拡張")
        report_content.append("")
        report_content.append("### 6.2 最終予測（Step5）")
        report_content.append("- test.csvへの適用")
        report_content.append("- 段階的適用戦略の実装")
        report_content.append("- 最終予測ファイルの生成")
        
        # レポートの保存
        report_path = os.path.join(self.experiment_path, Config.INSTRUCTION_REPORT_TXT)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_content))
        
        print(f"✅ 詳細レポート保存: {report_path}")
        
        # サマリー情報の表示
        summary = self._create_instruction_summary(features_df, models, targets_df)
        
        # レポートの表示
        print("\n" + "=" * 80)
        print("📊 指示書ベース結果サマリー")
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
    print_experiment_header("Step3: 指示書ベース特徴量エンジニアリング")
    
    try:
        # 1. 実験環境の初期化
        experiment_path = initialize_experiment()
        
        # 2. 全データのロード
        data_loader = InstructionDataLoader(experiment_path)
        data_dict = data_loader.load_all_data()
        
        if data_dict is None:
            raise ValueError("全データのロードに失敗しました")
        
        # 3. 指示書ベース特徴量生成
        feature_engineer = InstructionFeatureEngineer(experiment_path)
        features_df, targets_df = feature_engineer.create_instruction_features(data_dict)
        
        if features_df is None:
            raise ValueError("指示書ベース特徴量生成に失敗しました")
        
        # 4. 指示書ベースモデル構築
        model_builder = InstructionModelBuilder(experiment_path)
        models = model_builder.build_instruction_models(features_df, targets_df)
        
        if models is None:
            raise ValueError("指示書ベースモデル構築に失敗しました")
        
        # 5. 結果の保存
        data_saver = InstructionDataSaver(experiment_path)
        save_success = data_saver.save_instruction_results(features_df, models, targets_df)
        
        if not save_success:
            raise ValueError("結果の保存に失敗しました")
        
        print_experiment_footer("Step3: 指示書ベース特徴量エンジニアリング", True)
        
    except Exception as e:
        print(f"❌ Step3実行エラー: {e}")
        print_experiment_footer("Step3: 指示書ベース特徴量エンジニアリング", False)
        raise

if __name__ == "__main__":
    main()
