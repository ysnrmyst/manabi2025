#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code5 Step4: 高度特徴量エンジニアリング（完全再設計・最終版）
============================================================

設計思想:
- train.csvとtest.csvの各行を「指示書」として、1行ずつ処理
- 生の履歴データから、ベースライン特徴量と高度特徴量を一度に生成
- 厳格な時間軸管理によるデータリークの完全排除
- このステップは特徴量生成のみに集中（モデル構築はStep5）
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 設定クラス
# =============================================================================

class Config:
    """設定クラス"""
    DATA_PATH = '/content/drive/MyDrive/MDXQ'
    EXPERIMENT_PATH = '/content/drive/MyDrive/MDXQ/experiments'
    
    # ファイル名
    TRAIN_CSV = 'train.csv'
    TEST_CSV = 'test.csv'
    NIKKEI_CSV = 'Nikkei.csv'
    TRANSACTION_CSV = '約定データ一覧表.csv'
    HOLDING_FOLDER = '月次保有明細' # フォルダ名を指定
    SUITABILITY_CSV = '適合性判定シート一覧表.csv'
    PRODUCT_CSV = '商品リスト.csv'
    
    # 実験フォルダ名（JST）
    @staticmethod
    def get_experiment_folder():
        # JSTを直接指定（pytzなし）
        jst_time = datetime.now() + timedelta(hours=9)
        return jst_time.strftime('%Y%m%d_%H%M%S')

# =============================================================================
# 実験環境初期化
# =============================================================================

def initialize_experiment():
    """実験環境の初期化"""
    print("🔧 実験環境の初期化中...")
    
    # 既存の実験フォルダを検索
    if os.path.exists(Config.EXPERIMENT_PATH):
        experiment_folders = [f for f in os.listdir(Config.EXPERIMENT_PATH) 
                            if os.path.isdir(os.path.join(Config.EXPERIMENT_PATH, f))]
        if experiment_folders:
            # 最新の実験フォルダを使用
            latest_folder = sorted(experiment_folders)[-1]
            experiment_dir = os.path.join(Config.EXPERIMENT_PATH, latest_folder)
            print(f"📁 既存の実験フォルダを使用: {experiment_dir}")
        else:
            # 新しい実験フォルダを作成
            experiment_dir = os.path.join(Config.EXPERIMENT_PATH, Config.get_experiment_folder())
            os.makedirs(experiment_dir, exist_ok=True)
            print(f"📁 新しい実験フォルダを作成: {experiment_dir}")
    else:
        # experimentsフォルダが存在しない場合は作成
        os.makedirs(Config.EXPERIMENT_PATH, exist_ok=True)
        experiment_dir = os.path.join(Config.EXPERIMENT_PATH, Config.get_experiment_folder())
        os.makedirs(experiment_dir, exist_ok=True)
        print(f"📁 新しい実験フォルダを作成: {experiment_dir}")
    
    print(f"✅ 実験環境初期化完了: {experiment_dir}")
    return experiment_dir

# =============================================================================
# データローダー
# =============================================================================

class RawDataLoader:
    """高度特徴量生成に必要な生の履歴データを全てロードする"""
    
    def __init__(self):
        print("📂 RawDataLoader initialized.")

    def load_all_raw_data(self):
        """全ての生の履歴データをロード"""
        print("📂 全ての生の履歴データをロード中...")
        try:
            data = {}
            
            # 約定データ
            transaction_path = os.path.join(Config.DATA_PATH, Config.TRANSACTION_CSV)
            if os.path.exists(transaction_path):
                data['transaction'] = pd.read_csv(transaction_path)
                print(f"    ✅ 約定データ: {data['transaction'].shape}")
            else:
                print(f"    ⚠️ 約定データが見つかりません: {transaction_path}")
                data['transaction'] = pd.DataFrame()
            
            # 適合性判定
            suitability_path = os.path.join(Config.DATA_PATH, Config.SUITABILITY_CSV)
            if os.path.exists(suitability_path):
                data['suitability'] = pd.read_csv(suitability_path)
                print(f"    ✅ 適合性判定: {data['suitability'].shape}")
            else:
                print(f"    ⚠️ 適合性判定が見つかりません: {suitability_path}")
                data['suitability'] = pd.DataFrame()
            
            # 商品リスト
            product_path = os.path.join(Config.DATA_PATH, Config.PRODUCT_CSV)
            if os.path.exists(product_path):
                data['product'] = pd.read_csv(product_path)
                print(f"    ✅ 商品リスト: {data['product'].shape}")
            else:
                print(f"    ⚠️ 商品リストが見つかりません: {product_path}")
                data['product'] = pd.DataFrame()
            
            # 日経平均
            nikkei_path = os.path.join(Config.DATA_PATH, Config.NIKKEI_CSV)
            if os.path.exists(nikkei_path):
                data['nikkei'] = pd.read_csv(nikkei_path)
                print(f"    ✅ 日経平均: {data['nikkei'].shape}")
            else:
                print(f"    ⚠️ 日経平均が見つかりません: {nikkei_path}")
                data['nikkei'] = pd.DataFrame()
            
            # 月次保有明細
            data['holding'] = self._load_all_holdings()
            if not data['holding'].empty:
                print(f"    ✅ 月次保有明細: {data['holding'].shape}")

            # 日付カラムをdatetime型に変換（重要）
            if not data['transaction'].empty and '取引日' in data['transaction'].columns:
                data['transaction']['取引日'] = pd.to_datetime(data['transaction']['取引日'])
            
            if not data['suitability'].empty and '取引日' in data['suitability'].columns:
                data['suitability']['取引日'] = pd.to_datetime(data['suitability']['取引日'])
            
            if not data['nikkei'].empty and '基準年月' in data['nikkei'].columns:
                data['nikkei']['基準年月'] = pd.to_datetime(data['nikkei']['基準年月'], format='%Y/%m/%d')
            
            if not data['holding'].empty and '基準日' in data['holding'].columns:
                data['holding']['基準日'] = pd.to_datetime(data['holding']['基準日'])
            
            print("✅ 全ての生データロード完了")
            return data
        except Exception as e:
            print(f"❌ 生データロードエラー: {e}")
            import traceback
            print(traceback.format_exc())
            return None

    def _load_all_holdings(self):
        """全ての月次保有明細を結合してロード"""
        holding_folder_path = os.path.join(Config.DATA_PATH, Config.HOLDING_FOLDER)
        print(f"    📁 月次保有明細フォルダ: {holding_folder_path}")
        
        if not os.path.exists(holding_folder_path):
            print(f"    ⚠️ フォルダが存在しません: {holding_folder_path}")
            return pd.DataFrame()
        
        all_holdings = []
        try:
            for filename in os.listdir(holding_folder_path):
                if filename.endswith('.csv'):
                    filepath = os.path.join(holding_folder_path, filename)
                    print(f"    📄 読み込み中: {filename}")
                    df = pd.read_csv(filepath)
                    all_holdings.append(df)
            
            if not all_holdings:
                print("    ⚠️ CSVファイルが見つかりません")
                return pd.DataFrame()
            
            print(f"    ✅ {len(all_holdings)}個のCSVファイルを読み込み完了")
            return pd.concat(all_holdings, ignore_index=True)
            
        except Exception as e:
            print(f"    ❌ 月次保有明細読み込みエラー: {e}")
            return pd.DataFrame()


# =============================================================================
# 高度特徴量エンジニア（完全再設計・最終版）
# =============================================================================

class AdvancedFeatureEngineer:
    """指示書ベースで高度特徴量を生成する（最終版）"""
    
    def __init__(self, raw_data):
        self.raw_data = raw_data
        print("🔧 AdvancedFeatureEngineer initialized.")

    def create_features_for_all_instructions(self):
        """全ての指示書に対して特徴量を生成する"""
        print("🔧 全指示書に対する特徴量生成を開始...")
        
        # 指示書（train.csv + test.csv）をロード
        train_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.TRAIN_CSV))
        test_df = pd.read_csv(os.path.join(Config.DATA_PATH, Config.TEST_CSV))
        instruction_df = pd.concat([
            train_df.assign(data_type='train'),
            test_df.assign(data_type='test')
        ], ignore_index=True)
        
        print(f"📊 総指示書数: {len(instruction_df)}")

        features_list = []
        total_rows = len(instruction_df)
        
        # 各指示書をループ処理
        for idx, row in instruction_df.iterrows():
            if idx % 5000 == 0:
                print(f"    📊 処理進捗: {idx}/{total_rows} ({idx/total_rows*100:.1f}%)")
            
            try:
                customer_id = row['顧客ID']
                base_date = pd.to_datetime(row['基準年月'])
                
                # この指示書（顧客ID x 基準年月）に対する特徴量を生成
                features = self._generate_features_for_instruction(customer_id, base_date)
                
                # 元の指示書の情報も追加
                features['ID'] = row['ID']
                features['顧客ID'] = customer_id
                features['基準年月'] = base_date
                features['data_type'] = row['data_type']
                
                features_list.append(features)

            except Exception as e:
                print(f"    ⚠️ 指示書{idx} (顧客ID:{row.get('顧客ID')}) の処理エラー: {e}")
                continue
        
        final_features_df = pd.DataFrame(features_list)
        print(f"✅ 全特徴量生成完了: {final_features_df.shape}")
        
        return self._clean_features(final_features_df)

    def _generate_features_for_instruction(self, customer_id, base_date):
        """1つの指示書（顧客ID x 基準年月）に対する特徴量生成"""
        features = {}

        # G. 時系列・季節性特徴量
        features['year'] = base_date.year
        features['month'] = base_date.month
        features['quarter'] = base_date.quarter
        
        # 過去の履歴データをフィルタリング（データリーク防止の核心）
        past_transactions = self.raw_data['transaction'][
            (self.raw_data['transaction']['顧客ID'] == customer_id) &
            (self.raw_data['transaction']['取引日'] < base_date)
        ]
        past_holdings = self.raw_data['holding'][
            (self.raw_data['holding']['顧客ID'] == customer_id) &
            (self.raw_data['holding']['基準日'] < base_date)
        ]
        
        # C, D, J. 取引行動・ポートフォリオ・異常検知特徴量
        if not past_transactions.empty:
            for months in [3, 6, 12]:
                start_date = base_date - pd.DateOffset(months=months)
                recent_trans = past_transactions[past_transactions['取引日'] >= start_date]
                if not recent_trans.empty:
                    features[f'purchase_count_{months}m'] = recent_trans[recent_trans['取引コード'].isin([1, 2])].shape[0]
                    features[f'sale_count_{months}m'] = recent_trans[recent_trans['取引コード'].isin([3, 4])].shape[0]
                    features[f'purchase_amount_{months}m'] = recent_trans[recent_trans['取引コード'].isin([1, 2])]['取得価額'].sum()
                    features[f'sale_amount_{months}m'] = recent_trans[recent_trans['取引コード'] == 3]['売却価額'].sum()
            
            last_trans_date = past_transactions['取引日'].max()
            features['days_since_last_transaction'] = (base_date - last_trans_date).days

        # B, E. 保有資産・リスク特徴量
        if not past_holdings.empty:
            latest_holding_date = past_holdings['基準日'].max()
            latest_holdings = past_holdings[past_holdings['基準日'] == latest_holding_date]
            if not latest_holdings.empty:
                features['total_holding_value'] = latest_holdings['時価価額'].sum()
                features['total_profit_loss'] = latest_holdings['評価損益'].sum()
                features['portfolio_diversity'] = latest_holdings['商品カテゴリ'].nunique()
                features['holding_count'] = latest_holdings.shape[0]

        # I. 市場環境特徴量
        past_market = self.raw_data['nikkei'][self.raw_data['nikkei']['基準年月'] < base_date]
        if not past_market.empty:
            latest_market = past_market.iloc[-1]
            features['nikkei_latest'] = latest_market['終値']
            if len(past_market) >= 20:
                features['nikkei_volatility_20d'] = past_market['終値'].tail(20).std()

        # H. 複合・相互作用特徴量
        if features.get('total_holding_value', 0) > 0:
            features['profit_loss_ratio'] = features.get('total_profit_loss', 0) / features['total_holding_value']
        
        if features.get('purchase_count_3m', 0) > 0:
            features['activity_spike_3m'] = features['purchase_count_3m'] / (features.get('purchase_count_6m', 0) + 1)
            
        return features

    def _clean_features(self, df):
        """特徴量のクリーニング"""
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        return df

# =============================================================================
# メイン実行
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Step4: 高度特徴量エンジニアリング（完全再設計・最終版）")
    print("=" * 80)
    print(f"📅 開始時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒')} (JST)")
    
    try:
        # 1. 実験環境の初期化
        experiment_dir = initialize_experiment()
        
        # 2. 全ての生の履歴データをロード
        raw_data_loader = RawDataLoader()
        raw_data = raw_data_loader.load_all_raw_data()
        if raw_data is None:
            raise ValueError("生データのロードに失敗しました")
        
        # 3. 指示書ベースで全ての高度特徴量を生成
        feature_engineer = AdvancedFeatureEngineer(raw_data)
        advanced_features_df = feature_engineer.create_features_for_all_instructions()
        if advanced_features_df is None:
            raise ValueError("高度特徴量の生成に失敗しました")
        
        # 4. 結果の保存
        print("💾 結果の保存中...")
        features_path = os.path.join(experiment_dir, '04_advanced_features.pkl')
        advanced_features_df.to_pickle(features_path)
        print(f"✅ 高度特徴量データ保存完了: {features_path}")
        
        print("=" * 80)
        print("✅ Step4: 高度特徴量エンジニアリング（完全再設計・最終版） 成功")
        print("=" * 80)
        print(f"📅 終了時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒')} (JST)")
        
    except Exception as e:
        print(f"❌ Step4実行エラー: {e}")
        import traceback
        print(traceback.format_exc())
        print("=" * 80)
        print("❌ Step4: 高度特徴量エンジニアリング（完全再設計・最終版） 失敗")
        print("=" * 80)
        print(f"📅 終了時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒')} (JST)")

if __name__ == "__main__":
    main()