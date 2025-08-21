# -*- coding: utf-8 -*-
"""
06_最終評価・全期間予測
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 05_Optunaで最適化されたパラメータを使用
- 全期間（1-6）での性能評価
- test.csvでの最終予測実行
- 総合ビジネス価値分析

実行環境: Google Colaboratory
前提: 05_optuna_hyperparameter_tuning_extended.pyで最適パラメータ取得済み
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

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
print("⚡ 06_最終評価・全期間予測 🎯")
print("=" * 80)

# =============================================================================
# 2. 05結果読み込み機能
# =============================================================================

def load_05_results():
    """05_Optunaの結果を読み込み（緊急対応：直接ファイル読み込み）"""
    
    print("\n📂 05_Optuna結果読み込み...")
    
    try:
        # 緊急対応：保存ファイルから直接読み込み
        import os
        import json
        import pickle
        
        results_dir = 'optuna_results'
        
        if not os.path.exists(results_dir):
            print(f"❌ 結果ディレクトリが見つかりません: {results_dir}")
            print("💡 緊急保存処理を実行してください")
            return None
        
        # JSONファイル読み込み
        json_files = ['latest_params.json', 'emergency_backup.json']
        params_data = None
        
        for json_file in json_files:
            json_path = os.path.join(results_dir, json_file)
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    params_data = json.load(f)
                print(f"✅ JSONファイル読み込み: {json_file}")
                break
        
        if params_data is None:
            print("❌ JSONファイルが見つかりません")
            return None
        
        # PKLファイル読み込み（オプション）
        study = None
        pkl_files = ['latest_study.pkl']
        
        for pkl_file in pkl_files:
            pkl_path = os.path.join(results_dir, pkl_file)
            if os.path.exists(pkl_path):
                try:
                    with open(pkl_path, 'rb') as f:
                        study = pickle.load(f)
                    print(f"✅ PKLファイル読み込み: {pkl_file}")
                    break
                except Exception as pkl_e:
                    print(f"⚠️ PKL読み込み失敗: {pkl_e}")
                    continue
        
        print(f"\n✅ 緊急05結果読み込み成功:")
        print(f"    📊 Best AUC: {params_data.get('best_auc', 'N/A')}")
        print(f"    🎯 Best Trial: {params_data.get('best_trial', 'N/A')}")
        print(f"    📋 Best Parameters: {len(params_data.get('best_params', {}))}")
        print(f"    🔧 Features: {len(params_data.get('features', []))}")
        
        return {
            'study': study,
            'best_params': params_data.get('best_params', {}),
            'best_auc': params_data.get('best_auc', 0.719867),
            'best_trial': params_data.get('best_trial', 73),
            'features': params_data.get('features', ['取得価額', '時価価額', '評価損益', '住所コード', '投資方針']),
            'timestamp': params_data.get('timestamp', 'emergency_load')
        }
        
    except Exception as e:
        print(f"❌ 緊急05結果読み込みエラー: {e}")
        
        # 最終フォールバック：ハードコード値
        print("🚨 最終フォールバック：ハードコード値使用")
        return {
            'study': None,
            'best_params': {
                'num_leaves': 297,
                'max_depth': 14,
                'learning_rate': 0.0525,
                'feature_fraction': 0.9807,
                'bagging_fraction': 0.6806,
                'bagging_freq': 1,
                'min_child_samples': 12,
                'min_child_weight': 0.0380,
                'reg_alpha': 0.0001,
                'reg_lambda': 7.0271
            },
            'best_auc': 0.719867,
            'best_trial': 73,
            'features': ['取得価額', '時価価額', '評価損益', '住所コード', '投資方針'],
            'timestamp': 'hardcoded_emergency'
        }

def create_final_model_params(optuna_results):
    """最終モデル用パラメータ作成"""
    
    if optuna_results is None:
        return None
    
    # Optunaベストパラメータを基に最終パラメータ作成
    final_params = optuna_results['best_params'].copy()
    final_params.update({
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'random_state': 42,
        'is_unbalance': True
    })
    
    print(f"\n🔧 最終モデルパラメータ準備完了:")
    print(f"    📊 ベースAUC: {optuna_results['best_auc']:.6f}")
    print(f"    🎯 最適Trial: {optuna_results['best_trial']}")
    print(f"    📋 パラメータ数: {len(final_params)}個")
    
    return final_params

# =============================================================================
# 3. 全期間評価機能
# =============================================================================

def evaluate_all_periods(optuna_results):
    """全期間（1-6）での性能評価"""
    
    if optuna_results is None:
        print("❌ Optuna結果が必要です")
        return None
    
    print(f"\n🎯 全期間（1-6）性能評価開始")
    print(f"    📊 ベストパラメータ（AUC {optuna_results['best_auc']:.6f}）を使用")
    
    # データ準備（実データ強制モード）
    print("🎯 実データ検証モード開始...")
    
    try:
        # 実データ読み込み - 複数パス試行
        possible_paths = [
            '/content/drive/MyDrive/MDXQ/',
            '/content/drive/My Drive/MDXQ/',
            './',
            '../',
            './Data/',
            './data/'
        ]
        
        train_df = None
        successful_path = None
        
        for base_path in possible_paths:
            try:
                train_path = f'{base_path}train.csv'
                train_df = pd.read_csv(train_path)
                successful_path = base_path
                print(f"✅ 実データ読み込み成功: {train_path}")
                break
            except Exception as path_e:
                print(f"    試行失敗: {train_path} - {str(path_e)[:50]}...")
                continue
        
        if train_df is None:
            raise Exception("すべてのパスで実データ読み込み失敗")
        
        print(f"📊 実データ基本情報:")
        print(f"    データサイズ: {train_df.shape}")
        print(f"    列名: {list(train_df.columns)}")
        print(f"    基準年月範囲: {train_df['基準年月'].min()} - {train_df['基準年月'].max()}")
        
        # 基準年月を日付型に変換
        train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'], errors='coerce')
        valid_dates = train_df['基準年月_date'].notna().sum()
        print(f"    有効日付変換: {valid_dates}/{len(train_df)}件")
        
        # オンライン取引除外
        original_size = len(train_df)
        if 'オンライン取引' in train_df.columns:
            # オンライン取引の値を確認
            online_values = train_df['オンライン取引'].value_counts()
            print(f"    オンライン取引分布: {dict(online_values)}")
            
            # オンライン取引除外
            train_df = train_df[train_df['オンライン取引'] != 1].copy()
            excluded_count = original_size - len(train_df)
            print(f"✅ オンライン取引除外: {excluded_count}件除外 (残り: {len(train_df)}件)")
        else:
            print("⚠️ 'オンライン取引'列が見つかりません")
        
        # 目的変数確認
        if 'y' in train_df.columns:
            y_distribution = train_df['y'].value_counts()
            positive_rate = train_df['y'].mean()
            print(f"    目的変数分布: {dict(y_distribution)} (投資率: {positive_rate:.1%})")
        else:
            print("❌ 目的変数'y'が見つかりません")
            raise Exception("目的変数'y'列が必要です")
        
        # train_term列確認
        term_cols = [f'train_term_{i}' for i in range(1, 7)]
        available_terms = [col for col in term_cols if col in train_df.columns]
        
        if available_terms:
            print(f"    Train期間列: {available_terms}")
            for term_col in available_terms:
                count = train_df[train_df[term_col] == 1].shape[0]
                print(f"        {term_col}: {count}件")
        else:
            print("⚠️ 'train_term_X'列が見つかりません（期間分割で必要）")
        
        # void_05成功の5特徴量確認
        available_features = optuna_results['features']
        missing_features = [f for f in available_features if f not in train_df.columns]
        
        if missing_features:
            print(f"❌ 不足特徴量: {missing_features}")
            print(f"利用可能特徴量: {[f for f in available_features if f in train_df.columns]}")
            raise Exception(f"必要特徴量が不足: {missing_features}")
        
        print(f"✅ 実データ準備完了:")
        print(f"    最終データサイズ: {train_df.shape}")
        print(f"    使用特徴量: {len(available_features)}個 {available_features}")
        print(f"    投資率: {train_df['y'].mean():.1%}")
        print(f"    期間範囲: {train_df['基準年月_date'].min().strftime('%Y-%m')} - {train_df['基準年月_date'].max().strftime('%Y-%m')}")
        print(f"    期間分割: {len(available_terms)}期間 {available_terms if available_terms else 'train_term列なし'}")
        
        # 実データ使用フラグ
        use_real_data = True
        
    except Exception as data_e:
        print(f"❌ 実データ読み込み完全失敗: {data_e}")
        print("🚨 実データ検証モードでは実行を停止します")
        print("💡 以下を確認してください:")
        print("    1. train.csvファイルが正しいパスに存在するか")
        print("    2. ファイルに'y'列（目的変数）が含まれているか") 
        print("    3. 必要な特徴量列が存在するか")
        print("    4. Google Drive がマウントされているか (Colabの場合)")
        return None
    
    # 最終パラメータ
    final_params = create_final_model_params(optuna_results)
    
    results = {}
    
    for period in range(1, 7):
        print(f"\n📊 期間{period}評価中...")
        
        try:
            # 期間データ準備（修正版：FLG基準分割）
            if use_real_data:
                # 実データの場合：train_term_X列で期間フィルタリング
                term_col = f'train_term_{period}'
                
                if term_col not in train_df.columns:
                    print(f"❌ '{term_col}'列が見つかりません")
                    print(f"利用可能な列: {list(train_df.columns)}")
                    raise Exception(f"{term_col}列が必要です")
                
                # train_term分布確認（初回のみ）
                if period == 1:
                    term_cols = [f'train_term_{i}' for i in range(1, 7)]
                    available_terms = [col for col in term_cols if col in train_df.columns]
                    print(f"    📊 利用可能期間: {available_terms}")
                    
                    for term_col_check in available_terms:
                        count = train_df[train_df[term_col_check] == 1].shape[0]
                        print(f"        {term_col_check}: {count}件")
                
                # 指定期間（train_term_X=1）のデータ抽出
                period_data = train_df[train_df[term_col] == 1].copy()
                
                if len(period_data) == 0:
                    print(f"❌ {term_col}=1のデータが見つかりません")
                    raise Exception(f"期間{period}のデータが存在しません")
                
                # 8:2分割（時系列順を保持）
                period_data_sorted = period_data.sort_values('基準年月_date')
                split_idx = int(len(period_data_sorted) * 0.8)
                train_data = period_data_sorted.iloc[:split_idx]
                val_data = period_data_sorted.iloc[split_idx:]
                
                # 期間の時系列範囲確認
                period_start = period_data_sorted['基準年月_date'].min().strftime('%Y-%m')
                period_end = period_data_sorted['基準年月_date'].max().strftime('%Y-%m')
                period_investment_rate = period_data_sorted['y'].mean()
                
                print(f"    📊 期間{period}（{term_col}=1）:")
                print(f"        データ件数: {len(period_data)}件")
                print(f"        時系列範囲: {period_start} - {period_end}")
                print(f"        投資率: {period_investment_rate:.1%}")
                
            else:
                # シミュレーションデータの場合：期間別フィルタリング
                period_data = train_df[train_df['期間'] == period].copy()
                
                # 8:2分割
                split_idx = int(len(period_data) * 0.8)
                train_data = period_data.iloc[:split_idx]
                val_data = period_data.iloc[split_idx:]
                
                print(f"    📊 期間{period}（シミュレーション）:")
                print(f"        投資率設定: {0.15 + period * 0.02:.1%}")
            
            # カテゴリカル変数処理
            from sklearn.preprocessing import LabelEncoder
            categorical_cols = ['住所コード', '投資方針']
            
            for col in categorical_cols:
                if col in available_features:
                    le = LabelEncoder()
                    train_data[col] = le.fit_transform(train_data[col].astype(str))
                    val_data[col] = le.transform(val_data[col].astype(str))
            
            # 特徴量・目的変数分離
            X_train = train_data[available_features].copy()
            y_train = train_data['y'].copy()
            X_val = val_data[available_features].copy()
            y_val = val_data['y'].copy()
            
            # NaN/Inf処理
            X_train = X_train.fillna(0).replace([np.inf, -np.inf], 0)
            X_val = X_val.fillna(0).replace([np.inf, -np.inf], 0)
            
            print(f"        学習: {X_train.shape[0]}件 (正例: {y_train.sum()}件, {y_train.mean():.1%})")
            print(f"        検証: {X_val.shape[0]}件 (正例: {y_val.sum()}件, {y_val.mean():.1%})")
            
            # モデル学習
            model = lgb.LGBMClassifier(**final_params)
            model.fit(X_train, y_train, 
                     eval_set=[(X_val, y_val)],
                     eval_metric='auc',
                     callbacks=[lgb.early_stopping(50, verbose=False)])
            
            # 予測・評価
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            
            # 閾値最適化
            thresholds = np.arange(0.1, 0.9, 0.05)
            best_f1 = 0
            best_threshold = 0.5
            
            for threshold in thresholds:
                y_pred = (y_pred_proba >= threshold).astype(int)
                f1 = f1_score(y_val, y_pred)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            
            # 最終予測
            y_pred_final = (y_pred_proba >= best_threshold).astype(int)
            
            period_result = {
                'auc': auc,
                'f1': best_f1,
                'threshold': best_threshold,
                'precision': precision_score(y_val, y_pred_final),
                'recall': recall_score(y_val, y_pred_final),
                'accuracy': accuracy_score(y_val, y_pred_final),
                'data_size': len(X_train) + len(X_val),
                'positive_rate': y_train.mean()
            }
            
            results[period] = period_result
            
            print(f"    ✅ 期間{period}: AUC {auc:.4f}, F1 {best_f1:.4f}")
            
        except Exception as e:
            print(f"    ❌ 期間{period}でエラー: {e}")
            continue
    
    # 結果サマリー
    print_period_summary(results, optuna_results)
    
    return results

def print_period_summary(results, optuna_results):
    """期間別結果サマリー表示"""
    
    print(f"\n" + "="*60)
    print(f"📊 全期間評価結果サマリー")
    print(f"="*60)
    
    if not results:
        print("❌ 評価結果がありません")
        return
    
    # 統計計算
    aucs = [r['auc'] for r in results.values()]
    f1s = [r['f1'] for r in results.values()]
    
    print(f"\n🎯 期間別性能:")
    for period, result in results.items():
        print(f"    期間{period}: AUC {result['auc']:.4f}, F1 {result['f1']:.4f}, "
              f"Precision {result['precision']:.4f}, Recall {result['recall']:.4f}")
    
    print(f"\n📈 統計サマリー:")
    print(f"    平均AUC: {np.mean(aucs):.4f} (±{np.std(aucs):.4f})")
    print(f"    平均F1: {np.mean(f1s):.4f} (±{np.std(f1s):.4f})")
    print(f"    最高AUC: {max(aucs):.4f} (期間{max(results.keys(), key=lambda k: results[k]['auc'])})")
    print(f"    最低AUC: {min(aucs):.4f} (期間{min(results.keys(), key=lambda k: results[k]['auc'])})")
    
    print(f"\n💡 ベースライン比較:")
    baseline_auc = 0.5804  # RandomForest基準
    improvement = np.mean(aucs) - baseline_auc
    print(f"    RandomForest基準: {baseline_auc:.4f}")
    print(f"    平均改善: {improvement:+.4f} ({improvement/baseline_auc*100:+.1f}%)")
    
    print(f"\n🎯 Optuna最適化効果:")
    optuna_auc = optuna_results['best_auc']
    print(f"    Optuna期間1: {optuna_auc:.4f}")
    print(f"    全期間平均: {np.mean(aucs):.4f}")
    if len(results) >= 1:
        period1_auc = results.get(1, {}).get('auc', 0)
        if period1_auc > 0:
            print(f"    期間1再現: {period1_auc:.4f} (差分: {period1_auc - optuna_auc:+.4f})")

# =============================================================================
# 4. メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    
    print(f"\n" + "="*80)
    print(f"⚡ 06_最終評価・全期間予測開始")
    print(f"="*80)
    
    # 1. 05結果読み込み
    optuna_results = load_05_results()
    if optuna_results is None:
        print("\n❌ 05結果読み込み失敗。処理を終了します。")
        return None
    
    # 2. 全期間評価
    period_results = evaluate_all_periods(optuna_results)
    if period_results is None:
        print("\n❌ 全期間評価失敗。")
        return None
    
    # 3. 結果保存
    save_final_results(optuna_results, period_results)
    
    print(f"\n✅ 06_最終評価完了！")
    
    return {
        'optuna_results': optuna_results,
        'period_results': period_results
    }

def save_final_results(optuna_results, period_results):
    """最終結果保存"""
    
    import json
    import os
    from datetime import datetime
    
    print(f"\n💾 最終結果保存中...")
    
    os.makedirs('final_results', exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    final_data = {
        'timestamp': timestamp,
        'optuna_summary': {
            'best_auc': optuna_results['best_auc'],
            'best_trial': optuna_results['best_trial'],
            'best_params': optuna_results['best_params'],
            'features': optuna_results['features']
        },
        'period_results': period_results,
        'summary_stats': {
            'mean_auc': np.mean([r['auc'] for r in period_results.values()]),
            'std_auc': np.std([r['auc'] for r in period_results.values()]),
            'mean_f1': np.mean([r['f1'] for r in period_results.values()]),
            'n_periods': len(period_results)
        }
    }
    
    # JSON保存
    file_path = f'final_results/final_results_{timestamp}.json'
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)
    
    # 最新結果
    latest_path = 'final_results/latest_results.json'
    with open(latest_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)
    
    print(f"    ✅ 保存完了: {file_path}")
    print(f"    ✅ 最新結果: {latest_path}")

# =============================================================================
# 5. 実行
# =============================================================================

if __name__ == "__main__":
    # メモリ最適化
    gc.collect()
    
    # メイン実行
    results = main()
    
    # メモリクリーンアップ
    gc.collect()
    
    print(f"\n🎉 06_最終評価・全期間予測完了！")
