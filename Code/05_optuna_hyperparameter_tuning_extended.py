# -*- coding: utf-8 -*-
"""
05_Optunaハイパーパラメータ最適化（短縮版）
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 04_gbm_baseline_models.pyで選定された推奨モデル（LightGBM）の最適化
- 短縮版Optuna（20回試行・10分完了）によるAUC最大化
- 全期間1-6での最適化パラメータ性能評価
- 実用的な時間内での完結

実行環境: Google Colaboratory（GPU推奨）
前提: 04_gbm_baseline_models.pyでLightGBMが最優秀モデルとして選定済み
作成日: 2024年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

# Google Driveのマウント（Colab環境でのみ実行）
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Driveをマウントしました")
except ImportError:
    print("Google Colab環境ではありません。ローカル環境で実行中...")

# データ処理・分析ライブラリ
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import gc
import warnings
warnings.filterwarnings('ignore')

# 機械学習ライブラリ
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

# Optunaライブラリ
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    OPTUNA_AVAILABLE = True
    print("✅ Optuna利用可能")
except ImportError:
    print("❌ Optuna not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'optuna'])
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    OPTUNA_AVAILABLE = True

# 勾配ブースティングライブラリ
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
    print("✅ LightGBM利用可能")
except ImportError:
    print("❌ LightGBM not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'lightgbm'])
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True

# 日本語表示設定
try:
    import japanize_matplotlib
    print("日本語フォント設定完了")
except ImportError:
    plt.rcParams['font.family'] = 'DejaVu Sans'
    print("英語フォント使用")

# 表示設定
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 50)

print("=" * 80)
print("⚡ Optuna短縮版ハイパーパラメータ最適化・AUC最大化 🎯")
print("=" * 80)

# =============================================================================
# 2. 04の結果確定情報
# =============================================================================

def get_phase1_confirmed_results():
    """04_gbm_baseline_models.pyの確定結果"""
    
    print("\n📂 Phase1確定結果の読み込み...")
    print("    💡 04_gbm_baseline_models.pyの結果を基に最適化を実行")
    
    # 04で確定した結果
    phase1_results = {
        'recommended_model': 'lightgbm',
        'best_auc': 0.5828,
        'baseline_auc': 0.5806,  # RandomForest
        'available_features': get_optimized_features(),
        'phase1_success': True
    }
    
    print("    📋 Phase1確定情報:")
    print("        推奨モデル: LightGBM")
    print("        最高AUC: 0.5828")
    print("        基準AUC: 0.5806 (RandomForest)")
    print("        最適化対象: LightGBMハイパーパラメータ")
    
    return phase1_results

def get_optimized_features():
    """void_05準拠：基本5特徴量のみ"""
    
    # void_05で0.7144達成時の特徴量（完全再現）
    void_05_features = [
        '取得価額',    # 生データ
        '時価価額',    # 生データ
        '評価損益',    # 生データ
        '住所コード',  # カテゴリ
        '投資方針'     # カテゴリ
    ]
    
    print(f"    ✅ void_05準拠特徴量: {len(void_05_features)}個")
    print(f"        特徴量: {void_05_features}")
    return void_05_features

# =============================================================================
# 3. データ準備関数（03の関数活用）
# =============================================================================

def prepare_optimization_data():
    """void_05準拠データ準備（期間分割維持）"""
    
    print("\n🔧 void_05準拠データ準備...")
    
    try:
        # void_05準拠：シンプルなデータ読み込み
        print("    📊 void_05準拠：基本データ読み込み...")
        
        base_path = "/content/drive/MyDrive/MDXQ"
        train_df = pd.read_csv(f"{base_path}/train.csv", encoding='utf-8')
        
        # void_05準拠特徴量
        void_05_features = get_optimized_features()
        
        # 基準年月_dateの追加（期間分割に必要）
        if '基準年月_date' not in train_df.columns:
            train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'], format='%Y-%m')
        
        print("    ✅ void_05準拠データ準備完了")
        
        # 利用可能特徴量の確認
        available_features = [f for f in void_05_features if f in train_df.columns]
        missing_features = [f for f in void_05_features if f not in train_df.columns]
        
        print(f"    📋 特徴量状況:")
        print(f"        利用可能: {len(available_features)}/{len(void_05_features)}")
        if missing_features:
            print(f"        不足特徴量: {missing_features}")
        
        return train_df, available_features
        
    except Exception as e:
        print(f"    ❌ データ準備エラー: {e}")
        
        # 最小限フォールバック
        base_path = "/content/drive/MyDrive/MDXQ"
        train_df = pd.read_csv(f"{base_path}/train.csv", encoding='utf-8')
        train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'], format='%Y-%m')
        
        void_05_features = ['取得価額', '時価価額', '評価損益', '住所コード', '投資方針']
        return train_df, void_05_features

def prepare_period_data(train_df, available_features, period=1):
    """期間別データ準備"""
    
    print(f"    📊 期間{period}データ準備中...")
    
    # 期間データ抽出
    period_data = train_df[train_df[f'train_term_{period}'] == 1].copy()
    
    if len(period_data) == 0:
        raise ValueError(f"期間{period}にデータがありません")
    
    # 8:2分割
    split_point = int(len(period_data) * 0.8)
    train_data = period_data.iloc[:split_point]
    val_data = period_data.iloc[split_point:]
    
    # 特徴量・ターゲット分離
    X_train = train_data[available_features].copy()
    y_train = train_data['y'].copy()
    X_val = val_data[available_features].copy()
    y_val = val_data['y'].copy()
    
    # void_05準拠：最小限データクリーニング
    X_train, X_val = clean_void05_data(X_train, X_val)
    
    print(f"        ✅ 期間{period}: 学習{len(X_train)}件, 検証{len(X_val)}件")
    print(f"        正例比率: 学習{y_train.mean():.3f}, 検証{y_val.mean():.3f}")
    
    return X_train, X_val, y_train, y_val

def clean_void05_data(X_train, X_val):
    """void_05準拠：最小限データクリーニング"""
    
    # void_05と同じカテゴリカル変数処理
    for col in X_train.select_dtypes(include=['object']).columns:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        combined = pd.concat([X_train[col].astype(str), X_val[col].astype(str)])
        le.fit(combined)
        X_train[col] = le.transform(X_train[col].astype(str))
        X_val[col] = le.transform(X_val[col].astype(str))
    
    # void_05準拠：数値データは最小限処理
    X_train = X_train.fillna(0)
    X_val = X_val.fillna(0)
    
    return X_train, X_val

def clean_optimization_data(X_train, X_val):
    """従来の最適化用データクリーニング（未使用）"""
    
    # カテゴリカル変数の処理
    categorical_columns = X_train.select_dtypes(include=['object']).columns
    
    for col in categorical_columns:
        le = LabelEncoder()
        combined_values = pd.concat([X_train[col].astype(str), X_val[col].astype(str)])
        le.fit(combined_values)
        X_train[col] = le.transform(X_train[col].astype(str))
        X_val[col] = le.transform(X_val[col].astype(str))
    
    # NaN/Inf処理
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_val = X_val.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return X_train, X_val

# =============================================================================
# 4. 拡張版Optuna最適化（0.7目標）
# =============================================================================

def create_short_optuna_study():
    """拡張版Optuna最適化実行"""
    
    print("\n🚀 void_05準拠Optuna最適化開始（ランタイム安定版）")
    print("    ⏰ 予想実行時間: 25-35分")
    print("    🎯 目標: 100回試行でAUC 0.70+達成 (前回実績: Trial 5で0.7139)")
    print("    🔧 void_05手法: StratifiedKFold + lgb.Dataset + 対数スケール")
    print("    📊 void_05特徴量: 基本5特徴量のみ（生データ重視）")
    print("    💡 ランタイム対策: 100回試行・30分制限で安定実行")
    
    # データ準備
    train_df, available_features = prepare_optimization_data()
    
    # 期間1でメイン最適化（代表性が高い）
    X_train, X_val, y_train, y_val = prepare_period_data(train_df, available_features, period=1)
    
    # Optuna目的関数（void_05の0.7144達成手法を採用）
    def objective_extended(trial):
        """拡張版目的関数（StratifiedKFold + lgb.Dataset方式）"""
        
        # パラメータ探索範囲（void_05準拠、対数スケール採用）
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': 42,
            'is_unbalance': True,
            
            # void_05準拠パラメータ（対数スケール採用）
            'num_leaves': trial.suggest_int('num_leaves', 10, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'min_child_weight': trial.suggest_float('min_child_weight', 1e-3, 10.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }
        
        # void_05準拠：StratifiedKFold 3-fold CV
        from sklearn.model_selection import StratifiedKFold
        kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        auc_scores = []
        
        try:
            for fold, (train_idx, valid_idx) in enumerate(kfold.split(X_train, y_train)):
                X_fold_train = X_train.iloc[train_idx]
                y_fold_train = y_train.iloc[train_idx]
                X_fold_valid = X_train.iloc[valid_idx]
                y_fold_valid = y_train.iloc[valid_idx]
                
                # void_05準拠：lgb.Dataset使用
                train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
                valid_data = lgb.Dataset(X_fold_valid, label=y_fold_valid, reference=train_data)
                
                # void_05準拠：1000 boost rounds, early_stopping=50
                model = lgb.train(
                    params,
                    train_data,
                    valid_sets=[valid_data],
                    num_boost_round=1000,
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=50),
                        lgb.log_evaluation(period=0)
                    ]
                )
                
                # 予測とAUC計算
                y_pred_proba = model.predict(X_fold_valid, num_iteration=model.best_iteration)
                auc = roc_auc_score(y_fold_valid, y_pred_proba)
                auc_scores.append(auc)
                
                # 中間報告（Pruning用）
                trial.report(auc, fold)
                
                # Early stopping判定
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()
            
            # 平均AUCを返す（void_05と同じ評価方法）
            mean_auc = np.mean(auc_scores)
            return mean_auc
            
        except optuna.exceptions.TrialPruned:
            raise
        except Exception as e:
            print(f"        ⚠️ Trial失敗: {e}")
            return 0.5  # 失敗時は最低スコア
    
    # Optuna実行
    print("    🔄 最適化実行中...")
    
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    )
    
    # 実用版実行（100回試行、30分制限 - ランタイム安定版）
    study.optimize(objective_extended, n_trials=100, timeout=1800)
    
    # 結果表示
    print(f"\n🏆 ランタイム安定版Optuna完了!")
    print(f"    完了試行数: {len(study.trials)}")
    print(f"    Best Trial: {study.best_trial.number}")
    print(f"    Best AUC: {study.best_value:.6f}")
    print(f"    ベースライン比較: +{study.best_value - 0.5828:.4f}")
    
    if study.best_value >= 0.70:
        print("    🎉🏆 目標達成！前回実績レベル!")
        success_level = "target_achieved"
    elif study.best_value >= 0.68:
        print("    🎉 優秀な結果達成!")
        success_level = "excellent"
    elif study.best_value >= 0.65:
        print("    ✅ 良好な結果確認!")
        success_level = "good"
    elif study.best_value >= 0.60:
        print("    📝 部分的改善確認")
        success_level = "partial"
    else:
        print("    ⚠️ 更なる改善が必要")
        success_level = "need_work"
    
    print(f"\n📋 最優秀パラメータ:")
    for key, value in study.best_params.items():
        if isinstance(value, float):
            print(f"    {key}: {value:.4f}")
        else:
            print(f"    {key}: {value}")
    
    # 結果保存
    save_optuna_results(study, available_features)
    
    return study

def save_optuna_results(study, features):
    """Optuna結果を保存"""
    
    print(f"\n💾 Optuna結果保存中...")
    
    import pickle
    import json
    from datetime import datetime
    
    # 保存ディレクトリ作成
    import os
    os.makedirs('optuna_results', exist_ok=True)
    
    # タイムスタンプ
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Study object保存
    study_path = f'optuna_results/study_{timestamp}.pkl'
    with open(study_path, 'wb') as f:
        pickle.dump(study, f)
    
    # 2. ベストパラメータ保存（JSON）
    best_params_path = f'optuna_results/best_params_{timestamp}.json'
    results_data = {
        'timestamp': timestamp,
        'best_trial': study.best_trial.number,
        'best_auc': study.best_value,
        'best_params': study.best_params,
        'n_trials': len(study.trials),
        'features': features,
        'method': 'void_05_replication'
    }
    
    with open(best_params_path, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    
    # 3. 最新結果のシンボリックリンク（簡単アクセス用）
    latest_study = 'optuna_results/latest_study.pkl'
    latest_params = 'optuna_results/latest_params.json'
    
    # Windows対応
    try:
        if os.path.exists(latest_study):
            os.remove(latest_study)
        if os.path.exists(latest_params):
            os.remove(latest_params)
        
        import shutil
        shutil.copy2(study_path, latest_study)
        shutil.copy2(best_params_path, latest_params)
    except:
        pass
    
    print(f"    ✅ Study保存: {study_path}")
    print(f"    ✅ パラメータ保存: {best_params_path}")
    print(f"    ✅ 最新結果: optuna_results/latest_*")
    print(f"    📊 Best AUC: {study.best_value:.6f}")
    print(f"    🎯 Best Trial: {study.best_trial.number}")

def load_optuna_results(file_path=None):
    """保存されたOptuna結果を読み込み"""
    
    import pickle
    import json
    import os
    
    if file_path is None:
        # 最新結果を読み込み
        file_path = 'optuna_results/latest_study.pkl'
    
    if not os.path.exists(file_path):
        print(f"❌ ファイルが見つかりません: {file_path}")
        return None, None
    
    print(f"\n📂 Optuna結果読み込み中...")
    
    # Study読み込み
    with open(file_path, 'rb') as f:
        study = pickle.load(f)
    
    # パラメータ読み込み
    params_path = file_path.replace('study_', 'best_params_').replace('.pkl', '.json')
    if os.path.exists(params_path):
        with open(params_path, 'r', encoding='utf-8') as f:
            results_data = json.load(f)
    else:
        results_data = None
    
    print(f"    ✅ Study読み込み完了")
    print(f"    📊 Best AUC: {study.best_value:.6f}")
    print(f"    🎯 Best Trial: {study.best_trial.number}")
    print(f"    📋 Total Trials: {len(study.trials)}")
    
    return study, results_data

def list_saved_results():
    """保存された結果一覧表示"""
    
    import os
    import json
    
    results_dir = 'optuna_results'
    if not os.path.exists(results_dir):
        print("📁 保存された結果はありません")
        return []
    
    print(f"\n📋 保存されたOptuna結果一覧:")
    
    json_files = [f for f in os.listdir(results_dir) if f.startswith('best_params_') and f.endswith('.json')]
    json_files.sort(reverse=True)  # 新しい順
    
    results = []
    for i, file in enumerate(json_files):
        try:
            with open(os.path.join(results_dir, file), 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print(f"    {i+1}. {data['timestamp']} - AUC: {data['best_auc']:.6f} (Trial {data['best_trial']})")
            results.append(data)
        except:
            continue
    
    return results

# =============================================================================
# 5. 全期間評価
# =============================================================================

def evaluate_all_periods_optimized(best_params):
    """最適パラメータで全期間1-6評価"""
    
    print("\n📊 全期間最適化評価開始...")
    print("    🎯 最優秀パラメータで期間1-6を評価")
    
    # データ準備
    train_df, available_features = prepare_optimization_data()
    
    results = {}
    total_improvement = 0
    
    # ベースライン（04で確認済み）
    baseline_aucs = [0.5917, 0.5823, 0.5707, 0.5798, 0.5737, 0.5803]
    
    for period in range(1, 7):
        print(f"\n    📈 期間{period}評価中...")
        
        try:
            # 期間データ準備
            X_train, X_val, y_train, y_val = prepare_period_data(
                train_df, available_features, period
            )
            
            # 最適パラメータで学習
            model = lgb.LGBMClassifier(**best_params, random_state=42)
            model.fit(X_train, y_train)
            
            # 予測・評価
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            
            # 改善度計算
            baseline_auc = baseline_aucs[period-1]
            improvement = auc - baseline_auc
            total_improvement += improvement
            
            results[period] = {
                'auc': auc,
                'baseline': baseline_auc,
                'improvement': improvement,
                'success': auc >= 0.60
            }
            
            print(f"        AUC: {auc:.4f}")
            print(f"        ベースライン: {baseline_auc:.4f}")
            print(f"        改善: {improvement:+.4f}")
            
        except Exception as e:
            print(f"        ❌ 期間{period}エラー: {e}")
            results[period] = {
                'auc': 0.50, 'baseline': baseline_aucs[period-1], 
                'improvement': 0.0, 'success': False
            }
    
    # 全期間サマリー
    successful_periods = sum(1 for r in results.values() if r['success'])
    avg_auc = np.mean([r['auc'] for r in results.values()])
    avg_improvement = total_improvement / 6
    
    print(f"\n🎯 全期間評価結果:")
    print(f"    成功期間: {successful_periods}/6")
    print(f"    平均AUC: {avg_auc:.4f}")
    print(f"    平均改善: {avg_improvement:+.4f}")
    
    # 成功度評価
    if avg_improvement >= 0.05:
        overall_success = "excellent"
        print("    🎉 優秀な全期間改善達成!")
    elif avg_improvement >= 0.02:
        overall_success = "good"
        print("    ✅ 良好な全期間改善確認!")
    elif avg_improvement >= 0.00:
        overall_success = "partial"
        print("    📝 部分的改善確認")
    else:
        overall_success = "poor"
        print("    ⚠️ 全期間での改善限定的")
    
    return results, overall_success

# =============================================================================
# 6. 最終分析・推奨事項
# =============================================================================

def generate_final_recommendations(optuna_success, period_success, avg_improvement):
    """最終分析と推奨事項生成"""
    
    print("\n" + "="*80)
    print("📋 短縮版Optuna最適化 - 最終分析")
    print("="*80)
    
    print(f"\n🎯 最適化結果サマリー:")
    print(f"    Optuna成功度: {optuna_success}")
    print(f"    全期間成功度: {period_success}")
    print(f"    平均改善値: {avg_improvement:+.4f}")
    
    # 総合評価
    if optuna_success == "excellent" and period_success == "excellent":
        final_grade = "🌟 EXCELLENT"
        recommendation = "immediate_deployment"
    elif optuna_success in ["excellent", "good"] and period_success in ["excellent", "good"]:
        final_grade = "✅ GOOD"
        recommendation = "consider_deployment"
    elif optuna_success in ["good", "partial"] or period_success in ["good", "partial"]:
        final_grade = "📝 ACCEPTABLE"
        recommendation = "further_optimization"
    else:
        final_grade = "⚠️ NEEDS_WORK"
        recommendation = "major_revision"
    
    print(f"\n🏆 総合評価: {final_grade}")
    
    # 推奨事項
    print(f"\n📋 推奨事項:")
    
    if recommendation == "immediate_deployment":
        print("    1. 🚀 即座実用化推奨")
        print("    2. 📊 テストデータでの最終予測実行")
        print("    3. 💼 ビジネス価値の定量化")
        print("    4. 🎯 本格運用への移行準備")
        
    elif recommendation == "consider_deployment":
        print("    1. ✅ 実用化検討推奨")
        print("    2. 🔍 追加検証の実施")
        print("    3. 📈 特徴量エンジニアリング強化検討")
        print("    4. 🎯 段階的運用開始")
        
    elif recommendation == "further_optimization":
        print("    1. 🔧 更なる最適化実行")
        print("    2. 📊 月次保有明細データ統合検討")
        print("    3. 🎯 アンサンブルモデル検討")
        print("    4. ⚡ より長時間のOptuna実行")
        
    else:
        print("    1. 🔄 根本的アプローチ見直し")
        print("    2. 📊 問題設定・目的変数の再検討")
        print("    3. 🔍 データ品質向上")
        print("    4. 💡 外部データ統合検討")
    
    # 次期ステップ
    print(f"\n⏰ 推奨次期ステップ:")
    if recommendation in ["immediate_deployment", "consider_deployment"]:
        print("    📊 テストデータでの最終予測ファイル作成")
    else:
        print("    🔧 追加最適化手法の検討")
    
    return final_grade, recommendation

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    
    print("\n" + "="*80)
    print("🚀 短縮版Optuna最適化メイン処理開始")
    print("="*80)
    
    # Phase1結果確認
    phase1_results = get_phase1_confirmed_results()
    
    if not phase1_results['phase1_success']:
        print("❌ Phase1結果が不正です。04_gbm_baseline_models.pyを先に実行してください。")
        return None
    
    # 短縮版Optuna実行
    print("\n" + "="*60)
    print("⚡ Step 1: 短縮版Optuna最適化")
    print("="*60)
    
    study = create_short_optuna_study()
    best_params = study.best_params
    best_auc = study.best_value
    optuna_success = best_auc >= 0.60  # 成功判定
    
    # 全期間評価
    print("\n" + "="*60)
    print("📊 Step 2: 全期間最適化評価")
    print("="*60)
    
    period_results, period_success = evaluate_all_periods_optimized(best_params)
    
    # 平均改善値計算
    avg_improvement = np.mean([r['improvement'] for r in period_results.values()])
    
    # 最終分析
    print("\n" + "="*60)
    print("📋 Step 3: 最終分析・推奨事項")
    print("="*60)
    
    final_grade, recommendation = generate_final_recommendations(
        optuna_success, period_success, avg_improvement
    )
    
    # 結果返却
    results = {
        'phase1_results': phase1_results,
        'best_params': best_params,
        'best_auc': best_auc,
        'period_results': period_results,
        'avg_improvement': avg_improvement,
        'optuna_success': optuna_success,
        'period_success': period_success,
        'final_grade': final_grade,
        'recommendation': recommendation
    }
    
    print(f"\n✅ 短縮版Optuna最適化完了!")
    print(f"🎯 最終推奨: {recommendation}")
    
    return results

# =============================================================================
# 8. 実行
# =============================================================================

if __name__ == "__main__":
    # メモリ最適化
    gc.collect()
    
    # メイン実行
    results = main()
    
    # メモリクリーンアップ
    gc.collect()
    
    if results:
        print(f"\n🎉 処理完了！")
        print(f"📊 最良AUC: {results['best_auc']:.4f}")
        print(f"🎯 平均改善: {results['avg_improvement']:+.4f}")
    else:
        print(f"\n❌ 処理失敗")
