# -*- coding: utf-8 -*-
"""
05_Optunaハイパーパラメータ最適化
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 04_gbm_baseline_models.pyで選定された推奨モデルの最適化
- OptunaによるAUC最大化ハイパーパラメータチューニング
- 最終的なモデル性能とビジネス価値の評価
- RandomForest vs 最適化モデルの総合比較

実行環境: Google Colaboratory（GPU推奨、長時間実行）
前提: 04_gbm_baseline_models.pyで推奨モデルが選定済み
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
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve
)

# ハイパーパラメータ最適化ライブラリ
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    print("✅ Optuna インポート成功")
    OPTUNA_AVAILABLE = True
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
except ImportError:
    print("❌ LightGBM not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'lightgbm'])
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    print("❌ XGBoost not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'xgboost'])
    import xgboost as xgb
    XGBOOST_AVAILABLE = True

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
print("⚡ Optunaハイパーパラメータ最適化・AUC最大化 🎯")
print("=" * 80)

# =============================================================================
# 2. 04_gbm_baseline_models.pyの結果活用
# =============================================================================

def load_phase1_results():
    """Phase1の結果と推奨モデルを読み込み"""
    
    print("\n📂 Phase1結果の読み込み...")
    print("    💡 Phase1の結果を基に最適化を実行します")
    
    # Phase1の結果を手動設定（04_gbm_baseline_models.pyの実行結果より）
    print("    📋 Phase1実行結果の確定情報:")
    print("        推奨モデル: LightGBM")
    print("        最高AUC: 0.5828")
    print("        基準AUC: 0.5806 (RandomForest)")
    print("        利用特徴量: 35個（統計的選択済み）")
    
    # 確定した結果を返す
    phase1_results = {
        'recommended_model': 'lightgbm',
        'best_auc': 0.5828,
        'baseline_auc': 0.5806,
        'available_features': get_selected_features_35(),  # 35特徴量を返す関数
        'phase1_success': True
    }
    
    return phase1_results

def get_selected_features_35():
    """Phase1で選択された35特徴量を返す"""
    
    # 03_baseline_model.pyと04_gbm_baseline_models.pyで確認された共通重要特徴量
    selected_features = [
        # 対数変換特徴量（最重要）
        '時価価額_対数', '取得価額_対数', '取得価額_対数調整',
        
        # 投資活動特徴量
        '投資有無', '投資活動_3ヶ月', '投資活動_6ヶ月',
        
        # 交互作用特徴量（重要）
        '無活動×投資規模', '季節×投資頻度', '損益率×経験', '時価価額×履歴',
        '投資頻度×パフォーマンス', '経験×最近パフォーマンス', '前回経過×時価価額',
        
        # カテゴリ特徴量
        '損益率_カテゴリ', '投資規模_細分類', '投資規模_カテゴリ',
        
        # 処理済み基本特徴量
        '時価価額_処理済み', '取得価額_処理済み', '評価損益_処理済み', '損益率',
        '投資規模_合成', '投資効率_比率',
        
        # ラグ特徴量
        '取得価額_1ヶ月前', '時価価額_1ヶ月前', '損益率_1ヶ月前',
        '取得価額_2ヶ月前', '時価価額_2ヶ月前', '損益率_2ヶ月前',
        
        # ローリング統計
        '時価価額_移動平均_3ヶ月', '損益率_移動平均_3ヶ月', '時価価額_移動平均_6ヶ月',
        '損益率_移動平均_6ヶ月',
        
        # 基本情報
        'year', 'month', '住所コード', '投資方針'
    ]
    
    print(f"    ✅ 選択特徴量確定: {len(selected_features)}個")
    return selected_features

def prepare_fallback_data():
    """フォールバック: Phase1結果なしでのデータ準備"""
    
    print("\n🔧 フォールバック データ準備...")
    
    # 基本的なデータ読み込みと特徴量準備
    base_path = "/content/drive/MyDrive/MDXQ"
    train_df = pd.read_csv(f"{base_path}/train.csv", encoding='utf-8')
    
    # 簡易特徴量セット
    basic_features = [
        '取得価額', '時価価額', '評価損益', '住所コード', '投資方針'
    ]
    
    # データ準備
    train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'], format='%Y-%m')
    split_data = train_df[train_df['基準年月_date'] < '2022-03-01'].copy()
    
    split_point = int(len(split_data) * 0.8)
    train_data = split_data.iloc[:split_point]
    val_data = split_data.iloc[split_point:]
    
    # 特徴量とターゲット分離
    available_features = [f for f in basic_features if f in train_data.columns]
    
    X_train = train_data[available_features]
    y_train = train_data['y']
    X_val = val_data[available_features]
    y_val = val_data['y']
    
    # 簡易前処理
    for col in X_train.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        combined = pd.concat([X_train[col].astype(str), X_val[col].astype(str)])
        le.fit(combined)
        X_train[col] = le.transform(X_train[col].astype(str))
        X_val[col] = le.transform(X_val[col].astype(str))
    
    return {
        'recommended_model': 'LightGBM',  # デフォルト
        'best_auc': 0.58,
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'available_features': available_features
    }

# =============================================================================
# 3. Optuna最適化関数（LightGBM）
# =============================================================================

def create_lightgbm_objective(X_train, y_train, X_val, y_val, cv_folds=3):
    """LightGBM用Optuna目標関数作成"""
    
    def objective(trial):
        # ハイパーパラメータ探索空間
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': 42,
            'is_unbalance': True,
            
            # 最適化対象パラメータ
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
        
        # クロスバリデーション評価
        kfold = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        auc_scores = []
        
        for fold, (train_idx, valid_idx) in enumerate(kfold.split(X_train, y_train)):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_valid = X_train.iloc[valid_idx]
            y_fold_valid = y_train.iloc[valid_idx]
            
            # データセット作成
            train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
            valid_data = lgb.Dataset(X_fold_valid, label=y_fold_valid, reference=train_data)
            
            # 学習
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
        
        # 平均AUCを返す
        mean_auc = np.mean(auc_scores)
        return mean_auc
    
    return objective

def optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=100):
    """LightGBMハイパーパラメータ最適化"""
    
    print("\n💡 LightGBM Optuna最適化開始...")
    print(f"    🎯 目標: AUC最大化")
    print(f"    🔬 試行回数: {n_trials}")
    print(f"    ⏱️ 予想時間: {n_trials//10}-{n_trials//5}分")
    
    # Optuna研究作成
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    )
    
    # 目標関数作成
    objective = create_lightgbm_objective(X_train, y_train, X_val, y_val)
    
    # 最適化実行
    print("    🚀 最適化実行中...")
    study.optimize(objective, n_trials=n_trials, timeout=3600)  # 1時間タイムアウト
    
    # 結果表示
    print(f"\n    🏆 最適化完了:")
    print(f"        最高AUC: {study.best_value:.4f}")
    print(f"        完了試行数: {len(study.trials)}")
    print(f"        最適パラメータ:")
    
    for key, value in study.best_params.items():
        print(f"            {key}: {value}")
    
    return study

# =============================================================================
# 4. Optuna最適化関数（XGBoost）
# =============================================================================

def create_xgboost_objective(X_train, y_train, X_val, y_val, cv_folds=3):
    """XGBoost用Optuna目標関数作成"""
    
    # クラス不均衡比率計算
    negative_count = sum(y_train == 0)
    positive_count = sum(y_train == 1)
    scale_pos_weight = negative_count / positive_count
    
    def objective(trial):
        # ハイパーパラメータ探索空間
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'verbosity': 0,
            'random_state': 42,
            'scale_pos_weight': scale_pos_weight,
            
            # 最適化対象パラメータ
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
            'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }
        
        # クロスバリデーション評価
        kfold = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        auc_scores = []
        
        for fold, (train_idx, valid_idx) in enumerate(kfold.split(X_train, y_train)):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_valid = X_train.iloc[valid_idx]
            y_fold_valid = y_train.iloc[valid_idx]
            
            # データセット作成
            dtrain = xgb.DMatrix(X_fold_train, label=y_fold_train)
            dvalid = xgb.DMatrix(X_fold_valid, label=y_fold_valid)
            
            # 学習
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=1000,
                evals=[(dvalid, 'validation')],
                early_stopping_rounds=50,
                verbose_eval=False
            )
            
            # 予測とAUC計算
            y_pred_proba = model.predict(dvalid, iteration_range=(0, model.best_iteration))
            auc = roc_auc_score(y_fold_valid, y_pred_proba)
            auc_scores.append(auc)
            
            # 中間報告（Pruning用）
            trial.report(auc, fold)
            
            # Early stopping判定
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
        
        # 平均AUCを返す
        mean_auc = np.mean(auc_scores)
        return mean_auc
    
    return objective

def optimize_xgboost(X_train, y_train, X_val, y_val, n_trials=100):
    """XGBoostハイパーパラメータ最適化"""
    
    print("\n🚀 XGBoost Optuna最適化開始...")
    print(f"    🎯 目標: AUC最大化")
    print(f"    🔬 試行回数: {n_trials}")
    print(f"    ⏱️ 予想時間: {n_trials//8}-{n_trials//4}分")
    
    # Optuna研究作成
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    )
    
    # 目標関数作成
    objective = create_xgboost_objective(X_train, y_train, X_val, y_val)
    
    # 最適化実行
    print("    🚀 最適化実行中...")
    study.optimize(objective, n_trials=n_trials, timeout=3600)  # 1時間タイムアウト
    
    # 結果表示
    print(f"\n    🏆 最適化完了:")
    print(f"        最高AUC: {study.best_value:.4f}")
    print(f"        完了試行数: {len(study.trials)}")
    print(f"        最適パラメータ:")
    
    for key, value in study.best_params.items():
        print(f"            {key}: {value}")
    
    return study

# =============================================================================
# 5. 最適モデル学習・評価関数
# =============================================================================

def train_optimized_model(study, model_type, X_train, y_train, X_val, y_val):
    """最適パラメータでのモデル学習と評価"""
    
    print(f"\n🎯 最適化{model_type}モデル学習...")
    
    if model_type == 'LightGBM':
        return train_optimized_lightgbm(study, X_train, y_train, X_val, y_val)
    elif model_type == 'XGBoost':
        return train_optimized_xgboost(study, X_train, y_train, X_val, y_val)
    else:
        raise ValueError(f"未対応モデル: {model_type}")

def train_optimized_lightgbm(study, X_train, y_train, X_val, y_val):
    """最適化LightGBMモデル学習"""
    
    # 最適パラメータ設定
    params = study.best_params.copy()
    params.update({
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'random_state': 42,
        'is_unbalance': True
    })
    
    # データセット作成
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # 最適モデル学習
    print("    🔄 最適パラメータで学習中...")
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=2000,  # より多くの反復
        callbacks=[
            lgb.early_stopping(stopping_rounds=100),
            lgb.log_evaluation(period=100)
        ]
    )
    
    # 予測と評価
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # 最適閾値探索
    optimal_threshold = find_optimal_threshold(y_val, y_pred_proba)
    y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
    
    metrics = calculate_detailed_metrics(y_val, y_pred_optimal, y_pred_proba, "最適化LightGBM", optimal_threshold)
    
    return model, metrics, optimal_threshold

def train_optimized_xgboost(study, X_train, y_train, X_val, y_val):
    """最適化XGBoostモデル学習"""
    
    # クラス不均衡比率
    negative_count = sum(y_train == 0)
    positive_count = sum(y_train == 1)
    scale_pos_weight = negative_count / positive_count
    
    # 最適パラメータ設定
    params = study.best_params.copy()
    params.update({
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'verbosity': 0,
        'random_state': 42,
        'scale_pos_weight': scale_pos_weight
    })
    
    # データセット作成
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # 最適モデル学習
    print("    🔄 最適パラメータで学習中...")
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2000,  # より多くの反復
        evals=[(dval, 'validation')],
        early_stopping_rounds=100,
        verbose_eval=100
    )
    
    # 予測と評価
    y_pred_proba = model.predict(dval, iteration_range=(0, model.best_iteration))
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # 最適閾値探索
    optimal_threshold = find_optimal_threshold(y_val, y_pred_proba)
    y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
    
    metrics = calculate_detailed_metrics(y_val, y_pred_optimal, y_pred_proba, "最適化XGBoost", optimal_threshold)
    
    return model, metrics, optimal_threshold

def find_optimal_threshold(y_true, y_pred_proba, metric='f1'):
    """最適閾値探索（F1-Score最大化）"""
    
    thresholds = np.arange(0.1, 0.9, 0.02)
    best_score = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(y_true, y_pred_thresh, zero_division=0)
        elif metric == 'auc':
            score = roc_auc_score(y_true, y_pred_proba)
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold

def calculate_detailed_metrics(y_true, y_pred, y_pred_proba, model_name, threshold):
    """詳細評価指標計算"""
    
    # 基本評価指標
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    # 混同行列
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # 確率分離度
    pos_probs = y_pred_proba[y_true == 1]
    neg_probs = y_pred_proba[y_true == 0]
    prob_separation = pos_probs.mean() - neg_probs.mean()
    
    # ビジネス価値指標
    total_positives = sum(y_true == 1)
    captured_positives = tp
    capture_rate = captured_positives / total_positives if total_positives > 0 else 0
    
    precision_improvement = precision - 0.25  # ランダム予測比較
    recall_improvement = recall - 0.25
    
    # 結果表示
    print(f"\n    📊 {model_name} 最終結果:")
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    🏆 AUC:         {auc:.4f}")
    print(f"    🎯 最適閾値:     {threshold:.3f}")
    print(f"    📈 Accuracy:    {accuracy:.4f}")
    print(f"    🎯 Precision:   {precision:.4f}")
    print(f"    📈 Recall:      {recall:.4f}")
    print(f"    🎯 F1-Score:    {f1:.4f}")
    print(f"    📊 確率分離度:   {prob_separation:.4f}")
    print(f"    💼 投資機会捕捉率: {capture_rate:.1%}")
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc': auc,
        'threshold': threshold,
        'confusion_matrix': cm,
        'probability_separation': prob_separation,
        'capture_rate': capture_rate,
        'precision_improvement': precision_improvement,
        'recall_improvement': recall_improvement,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

# =============================================================================
# 6. 総合比較・ビジネス価値分析関数
# =============================================================================

def comprehensive_final_comparison(rf_baseline_auc, optimized_metrics):
    """RandomForest vs 最適化モデルの総合比較とビジネス価値分析"""
    
    print("\n" + "="*80)
    print("🏆 総合最終比較・ビジネス価値分析")
    print("="*80)
    
    # AUC改善度分析
    auc_improvement = optimized_metrics['auc'] - rf_baseline_auc
    auc_improvement_pct = (auc_improvement / rf_baseline_auc) * 100
    
    print(f"\n📈 AUC改善度分析:")
    print(f"    RandomForest ベースライン: {rf_baseline_auc:.4f}")
    print(f"    {optimized_metrics['model_name']:20s}: {optimized_metrics['auc']:.4f}")
    print(f"    絶対改善: {auc_improvement:+.4f}")
    print(f"    相対改善: {auc_improvement_pct:+.1f}%")
    
    # 成功判定
    if auc_improvement >= 0.03:
        success_level = "大成功"
        emoji = "🎉"
    elif auc_improvement >= 0.02:
        success_level = "成功"
        emoji = "✅"
    elif auc_improvement >= 0.01:
        success_level = "改善"
        emoji = "📈"
    else:
        success_level = "限定的"
        emoji = "⚠️"
    
    print(f"\n{emoji} 最適化判定: {success_level}")
    
    # ビジネス価値分析
    print(f"\n💼 ビジネス価値分析:")
    print(f"    投資機会捕捉率: {optimized_metrics['capture_rate']:.1%}")
    print(f"    予測精度: {optimized_metrics['precision']:.1%}")
    print(f"    投資見逃し率: {1-optimized_metrics['recall']:.1%}")
    
    # F1-Score最適化の効果
    print(f"    最適閾値: {optimized_metrics['threshold']:.3f}")
    print(f"    F1-Score: {optimized_metrics['f1_score']:.4f}")
    
    # ROI概算（簡易版）
    print(f"\n💰 期待ROI概算（簡易版）:")
    
    # 仮定: 1件の投資機会発見価値を10万円、誤判定コストを2万円とする
    investment_value = 100000  # 円
    false_positive_cost = 20000  # 円
    
    tp = optimized_metrics['confusion_matrix'][1, 1]
    fp = optimized_metrics['confusion_matrix'][0, 1]
    
    total_value = tp * investment_value - fp * false_positive_cost
    total_value_per_customer = total_value / (tp + fp) if (tp + fp) > 0 else 0
    
    print(f"    真の投資機会発見: {tp}件 × {investment_value:,}円 = {tp * investment_value:,}円")
    print(f"    誤判定コスト: {fp}件 × {false_positive_cost:,}円 = {fp * false_positive_cost:,}円")
    print(f"    正味価値: {total_value:,}円")
    print(f"    顧客あたり価値: {total_value_per_customer:,.0f}円")
    
    return {
        'auc_improvement': auc_improvement,
        'auc_improvement_pct': auc_improvement_pct,
        'success_level': success_level,
        'total_business_value': total_value,
        'value_per_customer': total_value_per_customer
    }

def generate_final_recommendations(business_analysis, optimized_metrics):
    """最終推奨事項とアクションプラン生成"""
    
    print(f"\n" + "="*80)
    print("🎯 最終推奨事項とアクションプラン")
    print("="*80)
    
    success_level = business_analysis['success_level']
    auc_improvement = business_analysis['auc_improvement']
    
    print(f"\n📋 総合評価:")
    print(f"    最適化成果: {success_level}")
    print(f"    AUC改善: {auc_improvement:+.4f}")
    print(f"    最終AUC: {optimized_metrics['auc']:.4f}")
    print(f"    ビジネス価値: {business_analysis['total_business_value']:,}円")
    
    # 推奨アクション
    print(f"\n🚀 推奨アクション:")
    
    if success_level in ["大成功", "成功"]:
        print("    ✅ 期間2-6展開を強く推奨")
        print("    📊 期間別モデル構築・アンサンブル検討")
        print("    🎯 本番環境デプロイ準備開始")
        print("    📈 A/Bテスト設計・実施")
        
        next_steps = [
            "06_multi_period_models.py 実装",
            "07_ensemble_models.py 検討",
            "08_production_deployment.py 準備"
        ]
        
    elif success_level == "改善":
        print("    📈 改善確認・期間2-3で検証")
        print("    🔧 さらなる特徴量エンジニアリング")
        print("    🎯 アンサンブル手法検討")
        
        next_steps = [
            "特徴量エンジニアリング強化",
            "期間2-3での検証実行",
            "アンサンブル手法評価"
        ]
        
    else:
        print("    ⚠️ アプローチ見直し推奨")
        print("    🔧 根本的特徴量見直し")
        print("    🎯 外部データ活用検討")
        print("    📊 問題設定の再検討")
        
        next_steps = [
            "特徴量エンジニアリング根本見直し",
            "外部データソース検討",
            "問題設定・評価指標見直し"
        ]
    
    print(f"\n📝 具体的次ステップ:")
    for i, step in enumerate(next_steps, 1):
        print(f"    {i}. {step}")
    
    # 技術的推奨事項
    print(f"\n🔧 技術的推奨事項:")
    
    if optimized_metrics['auc'] >= 0.65:
        print("    🎯 現在のモデルアーキテクチャ維持")
        print("    📊 特徴量重要度を活用した解釈性向上")
    elif optimized_metrics['auc'] >= 0.60:
        print("    🔄 アンサンブル手法導入")
        print("    📈 特徴量選択最適化")
    else:
        print("    🔧 モデルアーキテクチャ見直し")
        print("    📊 深層学習手法検討")
    
    return next_steps

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    
    print("\n" + "="*80)
    print("⚡ Optunaハイパーパラメータ最適化・AUC最大化開始")
    print("="*80)
    
    # 1. Phase1結果読み込み
    try:
        phase1_results = load_phase1_results()
        
        recommended_model = phase1_results['recommended_model']
        baseline_auc = phase1_results['best_auc']
        
        # データ取得
        if 'X_train' in phase1_results:
            X_train = phase1_results['X_train']
            y_train = phase1_results['y_train']
            X_val = phase1_results['X_val']
            y_val = phase1_results['y_val']
            available_features = phase1_results['available_features']
        else:
            print("    ⚠️ 学習データが不足。フォールバック実行...")
            fallback_data = prepare_fallback_data()
            X_train = fallback_data['X_train']
            y_train = fallback_data['y_train']
            X_val = fallback_data['X_val']
            y_val = fallback_data['y_val']
            available_features = fallback_data['available_features']
            
    except Exception as e:
        print(f"❌ データ準備エラー: {e}")
        return None
    
    print(f"\n📊 最適化設定:")
    print(f"    推奨モデル: {recommended_model}")
    print(f"    ベースラインAUC: {baseline_auc:.4f}")
    print(f"    学習データ: {X_train.shape[0]}件")
    print(f"    検証データ: {X_val.shape[0]}件")
    print(f"    特徴量数: {len(available_features)}個")
    
    # 2. Optuna最適化実行
    print("\n" + "="*80)
    print(f"🎯 {recommended_model} Optuna最適化実行")
    print("="*80)
    
    if recommended_model == 'LightGBM' and LIGHTGBM_AVAILABLE:
        study = optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=200)
        optimized_model, optimized_metrics, optimal_threshold = train_optimized_model(
            study, 'LightGBM', X_train, y_train, X_val, y_val
        )
        
    elif recommended_model == 'XGBoost' and XGBOOST_AVAILABLE:
        study = optimize_xgboost(X_train, y_train, X_val, y_val, n_trials=200)
        optimized_model, optimized_metrics, optimal_threshold = train_optimized_model(
            study, 'XGBoost', X_train, y_train, X_val, y_val
        )
        
    else:
        print(f"❌ {recommended_model} が利用できません。LightGBMで代替実行...")
        study = optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=100)
        optimized_model, optimized_metrics, optimal_threshold = train_optimized_model(
            study, 'LightGBM', X_train, y_train, X_val, y_val
        )
    
    # 3. 総合比較とビジネス価値分析
    business_analysis = comprehensive_final_comparison(baseline_auc, optimized_metrics)
    
    # 4. 最終推奨事項
    next_steps = generate_final_recommendations(business_analysis, optimized_metrics)
    
    # 5. 最終サマリー
    print(f"\n" + "="*80)
    print("🎉 Phase2 Optuna最適化完了サマリー")
    print("="*80)
    
    print(f"\n🏆 最終成果:")
    print(f"    ベースラインAUC: {baseline_auc:.4f}")
    print(f"    最適化後AUC: {optimized_metrics['auc']:.4f}")
    print(f"    AUC改善: {business_analysis['auc_improvement']:+.4f} ({business_analysis['auc_improvement_pct']:+.1f}%)")
    print(f"    成功レベル: {business_analysis['success_level']}")
    
    print(f"\n💼 ビジネス価値:")
    print(f"    投資機会捕捉率: {optimized_metrics['capture_rate']:.1%}")
    print(f"    予測精度: {optimized_metrics['precision']:.1%}")
    print(f"    期待価値: {business_analysis['total_business_value']:,}円")
    
    print(f"\n🎯 最適モデル設定:")
    print(f"    アルゴリズム: {optimized_metrics['model_name']}")
    print(f"    最適閾値: {optimal_threshold:.3f}")
    print(f"    最適パラメータ数: {len(study.best_params)}個")
    
    print(f"\n📝 次ステップ:")
    for i, step in enumerate(next_steps, 1):
        print(f"    {i}. {step}")
    
    print("\n✅ Optunaハイパーパラメータ最適化完了！")
    
    return {
        'study': study,
        'optimized_model': optimized_model,
        'optimized_metrics': optimized_metrics,
        'optimal_threshold': optimal_threshold,
        'business_analysis': business_analysis,
        'next_steps': next_steps,
        'recommended_model': recommended_model,
        'baseline_auc': baseline_auc
    }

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
    
    print(f"\n🎉 Optunaハイパーパラメータ最適化完了！")
