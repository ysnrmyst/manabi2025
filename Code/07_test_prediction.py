# -*- coding: utf-8 -*-
"""
07_test.csv最終予測
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 06で検証済みの最適パラメータを使用
- test.csvの全6期間で最終予測実行
- sample_submit.csv形式で提出用ファイル生成
- ビジネス価値分析と実装推奨事項

実行環境: Google Colaboratory
前提: 06_final_evaluation.pyで実データ検証済み
作成日: 2025年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import gc
import warnings
warnings.filterwarnings('ignore')

# 機械学習ライブラリ
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score

# LightGBM
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    print("❌ LightGBM not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'lightgbm'])
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True

print("=" * 80)
print("🎯 07_test.csv最終予測 🚀")
print("=" * 80)

# =============================================================================
# 2. 設定・パラメータ読み込み
# =============================================================================

def load_optimal_config():
    """最適設定を読み込み"""
    
    print("\n⚙️ 最適設定読み込み...")
    
    # 06で検証済みの最適パラメータ（AUC 0.6429達成）
    optimal_params = {
        'num_leaves': 297,
        'max_depth': 14,
        'learning_rate': 0.0525,
        'feature_fraction': 0.9807,
        'bagging_fraction': 0.6806,
        'bagging_freq': 1,
        'min_child_samples': 12,
        'min_child_weight': 0.0380,
        'reg_alpha': 0.0001,
        'reg_lambda': 7.0271,
        # 固定設定
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'random_state': 42,
        'is_unbalance': True
    }
    
    # void_05成功の5特徴量
    selected_features = ['取得価額', '時価価額', '評価損益', '住所コード', '投資方針']
    
    # 実データ検証結果
    validation_results = {
        'mean_auc': 0.6429,
        'std_auc': 0.0038,
        'mean_f1': 0.4291,
        'period_aucs': [0.6476, 0.6457, 0.6452, 0.6426, 0.6362, 0.6401]
    }
    
    print(f"✅ 最適設定読み込み完了:")
    print(f"    📊 検証AUC: {validation_results['mean_auc']:.4f} (±{validation_results['std_auc']:.4f})")
    print(f"    🔧 パラメータ数: {len(optimal_params)}")
    print(f"    📋 特徴量数: {len(selected_features)}")
    
    return optimal_params, selected_features, validation_results

# =============================================================================
# 3. データ読み込み・前処理
# =============================================================================

def load_train_test_data():
    """学習・テストデータ読み込み"""
    
    print("\n📂 学習・テストデータ読み込み...")
    
    try:
        # 複数パス試行
        possible_paths = [
            '/content/drive/MyDrive/MDXQ/',
            '/content/drive/My Drive/MDXQ/',
            './',
            '../',
            './Data/',
            './data/'
        ]
        
        train_df = None
        test_df = None
        successful_path = None
        
        for base_path in possible_paths:
            try:
                train_path = f'{base_path}train.csv'
                test_path = f'{base_path}test.csv'
                
                train_df = pd.read_csv(train_path)
                test_df = pd.read_csv(test_path)
                successful_path = base_path
                
                print(f"✅ データ読み込み成功: {successful_path}")
                break
                
            except Exception as path_e:
                continue
        
        if train_df is None or test_df is None:
            raise Exception("train.csv または test.csv の読み込みに失敗")
        
        # 基本情報表示
        print(f"📊 データ基本情報:")
        print(f"    学習データ: {train_df.shape}")
        print(f"    テストデータ: {test_df.shape}")
        
        # 日付変換
        train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'])
        test_df['基準年月_date'] = pd.to_datetime(test_df['基準年月'])
        
        # オンライン取引除外（学習データのみ）
        if 'オンライン取引' in train_df.columns:
            original_size = len(train_df)
            train_df = train_df[train_df['オンライン取引'] != 1].copy()
            print(f"    オンライン取引除外: {original_size - len(train_df)}件")
        
        # 期間情報確認
        train_terms = [f'train_term_{i}' for i in range(1, 7)]
        test_terms = [f'test_term_{i}' for i in range(1, 7)]
        
        available_train_terms = [col for col in train_terms if col in train_df.columns]
        available_test_terms = [col for col in test_terms if col in test_df.columns]
        
        print(f"    学習期間: {len(available_train_terms)}期間")
        print(f"    テスト期間: {len(available_test_terms)}期間")
        
        for i, term_col in enumerate(available_test_terms, 1):
            count = test_df[test_df[term_col] == 1].shape[0]
            print(f"        期間{i}: {count}件")
        
        return train_df, test_df, successful_path
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None, None, None

def prepare_features(df, features, is_train=True):
    """特徴量準備・前処理"""
    
    # 特徴量存在確認
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        print(f"❌ 不足特徴量: {missing_features}")
        return None
    
    # 特徴量抽出
    X = df[features].copy()
    
    # カテゴリカル変数処理
    categorical_cols = ['住所コード', '投資方針']
    
    for col in categorical_cols:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    
    # NaN/Inf処理
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    
    return X

# =============================================================================
# 4. 期間別モデル学習・予測
# =============================================================================

def train_period_model(train_df, period, optimal_params, selected_features):
    """期間別モデル学習"""
    
    print(f"    🔄 期間{period}モデル学習中...")
    
    # 期間データ抽出
    term_col = f'train_term_{period}'
    period_data = train_df[train_df[term_col] == 1].copy()
    
    if len(period_data) == 0:
        print(f"    ❌ 期間{period}の学習データなし")
        return None
    
    # 8:2分割
    period_data_sorted = period_data.sort_values('基準年月_date')
    split_idx = int(len(period_data_sorted) * 0.8)
    
    train_data = period_data_sorted.iloc[:split_idx]
    val_data = period_data_sorted.iloc[split_idx:]
    
    # 特徴量準備
    X_train = prepare_features(train_data, selected_features)
    y_train = train_data['y'].copy()
    X_val = prepare_features(val_data, selected_features)
    y_val = val_data['y'].copy()
    
    if X_train is None or X_val is None:
        print(f"    ❌ 期間{period}の特徴量準備失敗")
        return None
    
    # モデル学習
    model = lgb.LGBMClassifier(**optimal_params)
    model.fit(X_train, y_train,
             eval_set=[(X_val, y_val)],
             eval_metric='auc',
             callbacks=[lgb.early_stopping(50, verbose=False)])
    
    # 検証
    val_pred_proba = model.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_pred_proba)
    
    print(f"    ✅ 期間{period}: 学習{len(X_train)}件, 検証AUC {val_auc:.4f}")
    
    return model

def predict_test_period(model, test_df, period, selected_features):
    """期間別テスト予測"""
    
    print(f"    🎯 期間{period}予測実行中...")
    
    # テスト期間データ抽出
    term_col = f'test_term_{period}'
    
    if term_col not in test_df.columns:
        print(f"    ❌ {term_col}列が見つかりません")
        return None, None
    
    period_test = test_df[test_df[term_col] == 1].copy()
    
    if len(period_test) == 0:
        print(f"    ❌ 期間{period}のテストデータなし")
        return None, None
    
    # 特徴量準備
    X_test = prepare_features(period_test, selected_features, is_train=False)
    
    if X_test is None:
        print(f"    ❌ 期間{period}のテスト特徴量準備失敗")
        return None, None
    
    # 予測実行
    predictions = model.predict_proba(X_test)[:, 1]
    
    print(f"    ✅ 期間{period}: {len(period_test)}件予測完了")
    print(f"        予測確率: 平均{predictions.mean():.3f}, 範囲[{predictions.min():.3f}, {predictions.max():.3f}]")
    
    return period_test['ID'].values, predictions

# =============================================================================
# 5. 全期間予測実行
# =============================================================================

def execute_full_prediction():
    """全期間予測の実行"""
    
    print(f"\n🚀 全期間予測実行開始")
    print("=" * 60)
    
    # 設定読み込み
    optimal_params, selected_features, validation_results = load_optimal_config()
    
    # データ読み込み
    train_df, test_df, data_path = load_train_test_data()
    
    if train_df is None or test_df is None:
        print("❌ データ読み込み失敗。処理を終了します。")
        return None
    
    # 全期間の予測結果格納
    all_predictions = []
    period_models = {}
    
    for period in range(1, 7):
        print(f"\n📊 期間{period}処理中...")
        
        # 期間別モデル学習
        model = train_period_model(train_df, period, optimal_params, selected_features)
        
        if model is None:
            print(f"    ❌ 期間{period}モデル学習失敗")
            continue
        
        period_models[period] = model
        
        # 期間別テスト予測
        test_ids, predictions = predict_test_period(model, test_df, period, selected_features)
        
        if test_ids is None or predictions is None:
            print(f"    ❌ 期間{period}予測失敗")
            continue
        
        # 結果格納
        for test_id, pred in zip(test_ids, predictions):
            all_predictions.append({'ID': test_id, 'probability': pred})
    
    if not all_predictions:
        print("❌ 全期間で予測に失敗しました")
        return None
    
    # 結果DataFrame作成
    results_df = pd.DataFrame(all_predictions)
    
    print(f"\n✅ 全期間予測完了!")
    print(f"    総予測件数: {len(results_df)}")
    print(f"    ID範囲: {results_df['ID'].min()} - {results_df['ID'].max()}")
    print(f"    確率統計: 平均{results_df['probability'].mean():.3f}, "
          f"標準偏差{results_df['probability'].std():.3f}")
    print(f"    予測期間: {len(period_models)}期間")
    
    return results_df, period_models, validation_results

# =============================================================================
# 6. 結果保存・分析
# =============================================================================

def save_submission_file(results_df, data_path):
    """提出用ファイル保存"""
    
    print(f"\n💾 提出用ファイル保存中...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    try:
        # sample_submit.csv形式で保存
        # ヘッダーなし、インデックスなし
        submission_filename = f'submission_{timestamp}.csv'
        results_df[['ID', 'probability']].to_csv(submission_filename, 
                                                header=False, 
                                                index=False)
        
        print(f"✅ 提出ファイル保存: {submission_filename}")
        
        # 最新ファイル
        latest_filename = 'latest_submission.csv'
        results_df[['ID', 'probability']].to_csv(latest_filename,
                                                header=False,
                                                index=False)
        
        print(f"✅ 最新ファイル保存: {latest_filename}")
        
        # 詳細分析用（ヘッダー付き）
        analysis_filename = f'submission_analysis_{timestamp}.csv'
        results_df.to_csv(analysis_filename, index=False)
        
        print(f"✅ 分析用ファイル保存: {analysis_filename}")
        
        # ファイルサイズ確認
        import os
        size = os.path.getsize(submission_filename)
        print(f"    ファイルサイズ: {size:,} bytes")
        
        return submission_filename, latest_filename, analysis_filename
        
    except Exception as e:
        print(f"❌ ファイル保存エラー: {e}")
        return None, None, None

def analyze_prediction_results(results_df, period_models, validation_results):
    """予測結果分析"""
    
    print(f"\n📊 予測結果分析")
    print("=" * 60)
    
    # 基本統計
    print(f"🎯 予測統計:")
    print(f"    予測件数: {len(results_df):,}")
    print(f"    確率平均: {results_df['probability'].mean():.4f}")
    print(f"    確率標準偏差: {results_df['probability'].std():.4f}")
    print(f"    確率範囲: [{results_df['probability'].min():.4f}, {results_df['probability'].max():.4f}]")
    
    # 確率分布分析
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print(f"\n📈 確率分布分析:")
    
    for threshold in thresholds:
        count = (results_df['probability'] >= threshold).sum()
        percentage = count / len(results_df) * 100
        print(f"    確率 >= {threshold:.1f}: {count:,}件 ({percentage:.1f}%)")
    
    # ビジネス価値分析
    print(f"\n💼 ビジネス価値分析:")
    print(f"    検証済みAUC: {validation_results['mean_auc']:.4f} (±{validation_results['std_auc']:.4f})")
    print(f"    学習期間数: {len(period_models)}")
    
    # 推奨閾値提案
    recommended_thresholds = [0.3, 0.4, 0.5, 0.6]
    print(f"\n🎯 推奨閾値別ターゲット件数:")
    
    for threshold in recommended_thresholds:
        target_count = (results_df['probability'] >= threshold).sum()
        print(f"    閾値 {threshold:.1f}: {target_count:,}件")
    
    print(f"\n✅ 分析完了")

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    
    print(f"\n" + "="*80)
    print(f"🚀 07_test.csv最終予測開始")
    print(f"="*80)
    
    # メモリ最適化
    gc.collect()
    
    # 全期間予測実行
    results = execute_full_prediction()
    
    if results is None:
        print("\n❌ 予測実行失敗。処理を終了します。")
        return None
    
    results_df, period_models, validation_results = results
    
    # 提出ファイル保存
    save_files = save_submission_file(results_df, None)
    
    if save_files[0] is None:
        print("\n❌ ファイル保存失敗。")
        return None
    
    # 結果分析
    analyze_prediction_results(results_df, period_models, validation_results)
    
    # 完了メッセージ
    print(f"\n" + "="*80)
    print(f"🎉 07_test.csv最終予測完了!")
    print(f"="*80)
    
    print(f"📋 生成ファイル:")
    for filename in save_files:
        if filename:
            print(f"    ✅ {filename}")
    
    print(f"\n🎯 次のステップ:")
    print(f"    1. submission_*.csvをコンペに提出")
    print(f"    2. ビジネス実装の具体化検討") 
    print(f"    3. 本格運用システムの設計")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'results_df': results_df,
        'period_models': period_models,
        'validation_results': validation_results,
        'submission_files': save_files
    }

# =============================================================================
# 8. 実行
# =============================================================================

if __name__ == "__main__":
    final_results = main()
    print(f"\n🎊 07_test.csv最終予測システム完了！")
