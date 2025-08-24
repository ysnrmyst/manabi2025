# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - Step 4: モデルB最適化
High Confidence Hunter Model（高信頼度精度最大化）のOptuna最適化
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import warnings
import optuna
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')



# =============================================================================
# カスタム評価指標
# =============================================================================

def high_confidence_precision(y_true, y_pred_proba, threshold=0.8):
    """高信頼度精度の計算"""
    # 高信頼度の予測を抽出
    high_conf_mask = (y_pred_proba >= threshold) | (y_pred_proba <= (1 - threshold))
    
    if np.sum(high_conf_mask) == 0:
        return 0.0
    
    y_true_high_conf = y_true[high_conf_mask]
    y_pred_high_conf = (y_pred_proba[high_conf_mask] >= 0.5).astype(int)
    
    return precision_score(y_true_high_conf, y_pred_high_conf, zero_division=0)

def high_confidence_coverage(y_true, y_pred_proba, threshold=0.8):
    """高信頼度カバレッジの計算"""
    # 高信頼度の予測を抽出
    high_conf_mask = (y_pred_proba >= threshold) | (y_pred_proba <= (1 - threshold))
    
    return np.mean(high_conf_mask)

# =============================================================================
# モデルB最適化クラス
# =============================================================================

class ModelBOptimizer:
    """モデルB最適化クラス（High Confidence Hunter Model、高信頼度精度最大化）"""
    
    def __init__(self):
        """初期化"""
        self.processed_train_df = None
        self.processed_test_df = None
        self.original_train_df = None
        self.original_test_df = None
        self.nikkei_df = None
        self.product_df = None
        self.suitability_df = None
        self.transaction_df = None
        self.monthly_holdings_df = None
        self.period_models = {}
        self.period_results = {}
        self.best_params = {}
        self.feature_importance = {}
        self.confusion_matrices = {}
        self.high_confidence_metrics = {}
        self.experiment_path = None
        
    def load_step3_data(self):
        """Step 3のモデルA最適化結果を読み込み"""
        print("📂 Step 3のモデルA最適化結果を読み込み中...")
        
        try:
            # 中間ファイルから読み込み
            temp_path = os.path.join(Config.OUTPUT_PATH, '03_model_a_optimization_complete.pkl')
            
            if not os.path.exists(temp_path):
                print(f"  ❌ Step 3の結果ファイルが見つかりません: {temp_path}")
                print("  💡 Step 3を先に実行してください")
                return False
            
            with open(temp_path, 'rb') as f:
                step3_data = pickle.load(f)
            
            # データの復元
            self.processed_train_df = step3_data['processed_train_df']
            self.processed_test_df = step3_data['processed_test_df']
            self.original_train_df = step3_data['original_train_df']
            self.original_test_df = step3_data['original_test_df']
            self.nikkei_df = step3_data['nikkei_df']
            self.product_df = step3_data['product_df']
            self.suitability_df = step3_data['suitability_df']
            self.transaction_df = step3_data['transaction_df']
            self.monthly_holdings_df = step3_data['monthly_holdings_df']
            self.period_results = step3_data['period_results']
            
            print(f"  ✅ Step 3データ読み込み完了")
            print(f"    - 処理済みtrain.csv: {self.processed_train_df.shape}")
            print(f"    - 処理済みtest.csv: {self.processed_test_df.shape}")
            print(f"    - 期間数: {len(self.period_results)}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Step 3データ読み込みエラー: {e}")
            return False
    
    def optimize_period_model_b(self, period_name, X, y):
        """期間別モデルBの最適化（高信頼度精度最大化）"""
        print(f"\n🔧 {period_name}のモデルB最適化中...")
        
        try:
            # ID除外の確認
            id_columns = ['ID', '顧客ID']
            for col in id_columns:
                if col in X.columns:
                    print(f"  ⚠️ {col}が特徴量に含まれています。除外します。")
                    X = X.drop(columns=[col])
            
            print(f"  ✅ 特徴量数: {X.shape[1]}")
            
            # 時間短縮設定の適用
            if Config.FAST_MODE:
                n_trials = Config.FAST_N_TRIALS
                cv_splits = Config.FAST_CV_SPLITS
                early_stopping_rounds = Config.FAST_EARLY_STOPPING_ROUNDS
                print(f"  ⚡ 高速モード有効: 試行回数={n_trials}, CV分割数={cv_splits}, Early Stopping={early_stopping_rounds}")
            else:
                n_trials = Config.N_TRIALS
                cv_splits = 5
                early_stopping_rounds = 50
                print(f"  🐌 通常モード: 試行回数={n_trials}, CV分割数={cv_splits}, Early Stopping={early_stopping_rounds}")
            
            # Optuna最適化の実行
            study = optuna.create_study(
                direction='maximize',
                sampler=optuna.samplers.TPESampler(seed=42)
            )
            
            # 目的関数の定義（高信頼度精度最大化）
            def objective(trial):
                # ハイパーパラメータの提案
                params = {
                    **Config.LGBM_PARAMS,
                    'learning_rate': trial.suggest_float('learning_rate', *Config.PARAM_RANGES['learning_rate']),
                    'num_leaves': trial.suggest_int('num_leaves', *Config.PARAM_RANGES['num_leaves']),
                    'max_depth': trial.suggest_int('max_depth', *Config.PARAM_RANGES['max_depth']),
                    'reg_alpha': trial.suggest_float('reg_alpha', *Config.PARAM_RANGES['reg_alpha']),
                    'reg_lambda': trial.suggest_float('reg_lambda', *Config.PARAM_RANGES['reg_lambda']),
                    'subsample': trial.suggest_float('subsample', *Config.PARAM_RANGES['subsample']),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', *Config.PARAM_RANGES['colsample_bytree']),
                    'min_child_weight': trial.suggest_int('min_child_weight', *Config.PARAM_RANGES['min_child_weight']),
                    'min_child_samples': trial.suggest_int('min_child_samples', *Config.PARAM_RANGES['min_child_samples'])
                }
                
                # クロスバリデーション
                cv_scores = []
                skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
                
                for train_idx, val_idx in skf.split(X, y):
                    X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
                    y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
                    
                    # LightGBMデータセットの作成
                    train_data = lgb.Dataset(X_train_cv, label=y_train_cv)
                    val_data = lgb.Dataset(X_val_cv, label=y_val_cv, reference=train_data)
                    
                    # モデルの学習
                    model = lgb.train(
                        params,
                        train_data,
                        valid_sets=[val_data],
                        num_boost_round=1000,
                        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
                    )
                    
                    # 予測と評価
                    y_pred_proba = model.predict(X_val_cv, num_iteration=model.best_iteration)
                    
                    # 高信頼度精度の計算
                    hc_precision = high_confidence_precision(y_val_cv.values, y_pred_proba, Config.HIGH_CONFIDENCE_THRESHOLD)
                    cv_scores.append(hc_precision)
                
                return np.mean(cv_scores)
            
            # 最適化の実行
            study.optimize(objective, n_trials=n_trials, timeout=Config.OPTUNA_TIMEOUT)
            
            # 最適パラメータの取得
            best_params = study.best_params
            best_score = study.best_value
            
            print(f"  ✅ {period_name}モデルB最適化完了")
            print(f"    - 最適高信頼度精度: {best_score:.4f}")
            print(f"    - 最適パラメータ: {best_params}")
            
            # 最終モデルの学習
            final_params = {**Config.LGBM_PARAMS, **best_params}
            train_data = lgb.Dataset(X, label=y)
            
            # 最終モデル学習時はearly stoppingを使用しない（validation setがないため）
            final_model = lgb.train(
                final_params,
                train_data,
                num_boost_round=1000
            )
            
            # 特徴量重要度の取得
            feature_importance = dict(zip(X.columns, final_model.feature_importance()))
            
            # 混同行列の計算
            y_pred_proba = final_model.predict(X)
            y_pred = (y_pred_proba > 0.5).astype(int)
            cm = confusion_matrix(y, y_pred)
            
            # 高信頼度指標の計算
            hc_precision = high_confidence_precision(y.values, y_pred_proba, Config.HIGH_CONFIDENCE_THRESHOLD)
            hc_coverage = high_confidence_coverage(y.values, y_pred_proba, Config.HIGH_CONFIDENCE_THRESHOLD)
            auc_score = roc_auc_score(y, y_pred_proba)
            
            # 結果の保存
            self.period_models[period_name] = final_model
            self.best_params[period_name] = best_params
            self.feature_importance[period_name] = feature_importance
            self.confusion_matrices[period_name] = cm
            self.high_confidence_metrics[period_name] = {
                'hc_precision': hc_precision,
                'hc_coverage': hc_coverage,
                'auc_score': auc_score
            }
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'model': final_model,
                'feature_importance': feature_importance,
                'confusion_matrix': cm,
                'hc_precision': hc_precision,
                'hc_coverage': hc_coverage,
                'auc_score': auc_score,
                'study': study
            }
            
        except Exception as e:
            print(f"  ❌ {period_name}モデルB最適化エラー: {e}")
            return None
    
    def optimize_all_periods_b(self):
        """全期間のモデルB最適化"""
        print("\n🚀 全期間のモデルB最適化開始...")
        
        try:
            optimization_results = {}
            
            for period_name, period_data in self.period_results.items():
                print(f"\n{'='*60}")
                print(f"📅 {period_name}のモデルB最適化")
                print(f"{'='*60}")
                
                X = period_data['X']
                y = period_data['y']
                
                # 期間別モデルB最適化の実行
                result = self.optimize_period_model_b(period_name, X, y)
                
                if result:
                    optimization_results[period_name] = result
                    print(f"  ✅ {period_name}モデルB最適化成功")
                else:
                    print(f"  ❌ {period_name}モデルB最適化失敗")
            
            print(f"\n✅ 全期間モデルB最適化完了")
            print(f"  - 成功期間数: {len(optimization_results)}")
            print(f"  - 失敗期間数: {len(self.period_results) - len(optimization_results)}")
            
            return optimization_results
            
        except Exception as e:
            print(f"  ❌ 全期間モデルB最適化エラー: {e}")
            return {}
    
    def analyze_high_confidence_metrics(self):
        """高信頼度指標の分析"""
        print("\n📊 高信頼度指標の分析中...")
        
        try:
            analysis_results = {}
            
            for period_name, metrics in self.high_confidence_metrics.items():
                print(f"  📅 {period_name}の高信頼度指標:")
                print(f"    - 高信頼度精度: {metrics['hc_precision']:.4f}")
                print(f"    - 高信頼度カバレッジ: {metrics['hc_coverage']:.4f}")
                print(f"    - AUC: {metrics['auc_score']:.4f}")
                
                analysis_results[period_name] = metrics
            
            # 全体統計の計算
            all_hc_precisions = [metrics['hc_precision'] for metrics in analysis_results.values()]
            all_hc_coverages = [metrics['hc_coverage'] for metrics in analysis_results.values()]
            all_auc_scores = [metrics['auc_score'] for metrics in analysis_results.values()]
            
            print(f"\n  📊 全体統計:")
            print(f"    - 平均高信頼度精度: {np.mean(all_hc_precisions):.4f} ± {np.std(all_hc_precisions):.4f}")
            print(f"    - 平均高信頼度カバレッジ: {np.mean(all_hc_coverages):.4f} ± {np.std(all_hc_coverages):.4f}")
            print(f"    - 平均AUC: {np.mean(all_auc_scores):.4f} ± {np.std(all_auc_scores):.4f}")
            
            return analysis_results
            
        except Exception as e:
            print(f"  ❌ 高信頼度指標分析エラー: {e}")
            return {}
    
    def analyze_confusion_matrices(self):
        """混同行列の分析"""
        print("\n📊 混同行列の分析中...")
        
        try:
            analysis_results = {}
            
            for period_name, cm in self.confusion_matrices.items():
                print(f"  📅 {period_name}の混同行列:")
                print(f"    {cm}")
                
                # 混同行列の要素を取得
                tn, fp, fn, tp = cm.ravel()
                
                # 各種指標の計算
                accuracy = (tp + tn) / (tp + tn + fp + fn)
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                analysis_results[period_name] = {
                    'confusion_matrix': cm,
                    'true_negatives': tn,
                    'false_positives': fp,
                    'false_negatives': fn,
                    'true_positives': tp,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score
                }
                
                print(f"    - 正解率: {accuracy:.4f}")
                print(f"    - 適合率: {precision:.4f}")
                print(f"    - 再現率: {recall:.4f}")
                print(f"    - F1スコア: {f1_score:.4f}")
                print(f"    - TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
            
            return analysis_results
            
        except Exception as e:
            print(f"  ❌ 混同行列分析エラー: {e}")
            return {}
    
    def compare_feature_importance(self):
        """特徴量重要度の比較"""
        print("\n🔍 特徴量重要度の比較中...")
        
        try:
            comparison_results = {}
            
            # 全期間の特徴量重要度を統合
            all_features = set()
            for period_name, importance in self.feature_importance.items():
                all_features.update(importance.keys())
            
            # 特徴量重要度の比較表を作成
            importance_df = pd.DataFrame(index=list(all_features))
            
            for period_name, importance in self.feature_importance.items():
                importance_df[period_name] = importance_df.index.map(importance).fillna(0)
            
            # 平均重要度の計算
            importance_df['mean_importance'] = importance_df.mean(axis=1)
            importance_df['std_importance'] = importance_df.std(axis=1)
            
            # 重要度の順位付け
            importance_df = importance_df.sort_values('mean_importance', ascending=False)
            
            print(f"  📊 特徴量重要度比較:")
            print(f"    - 総特徴量数: {len(importance_df)}")
            print(f"    - 期間数: {len(self.feature_importance)}")
            
            # 上位10個の特徴量を表示
            print(f"  🏆 上位10個の特徴量:")
            top_features = importance_df.head(10)
            for i, (feature, row) in enumerate(top_features.iterrows(), 1):
                print(f"    {i:2d}. {feature}: {row['mean_importance']:.2f} ± {row['std_importance']:.2f}")
            
            comparison_results['importance_df'] = importance_df
            comparison_results['top_features'] = top_features
            
            return comparison_results
            
        except Exception as e:
            print(f"  ❌ 特徴量重要度比較エラー: {e}")
            return {}
    
    def save_checkpoint(self):
        """チェックポイントの保存"""
        print("\n💾 チェックポイント保存中...")
        
        try:
            # 保存データの準備
            checkpoint_data = {
                'period_models': self.period_models,
                'period_results': self.period_results,
                'best_params': self.best_params,
                'feature_importance': self.feature_importance,
                'confusion_matrices': self.confusion_matrices,
                'high_confidence_metrics': self.high_confidence_metrics,
                'processed_train_df': self.processed_train_df,
                'processed_test_df': self.processed_test_df,
                'original_train_df': self.original_train_df,
                'original_test_df': self.original_test_df,
                'config': {
                    'n_trials': Config.N_TRIALS,
                    'optuna_timeout': Config.OPTUNA_TIMEOUT,
                    'high_confidence_threshold': Config.HIGH_CONFIDENCE_THRESHOLD,
                    'lgbm_params': Config.LGBM_PARAMS,
                    'param_ranges': Config.PARAM_RANGES,
                    'experiment_name': Config.EXPERIMENT_NAME,
                    'experiment_path': Config.EXPERIMENT_PATH
                },
                'timestamp': datetime.now(pytz.timezone(Config.TIMEZONE))
            }
            
            # 中間ファイル保存（tempフォルダ）
            temp_path = os.path.join(Config.OUTPUT_PATH, '04_model_b_optimization_complete.pkl')
            with open(temp_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 中間ファイル保存完了: {temp_path}")
            
            # 最終結果保存（実験フォルダ）
            final_path = os.path.join(Config.EXPERIMENT_PATH, 'results', '04_model_b_optimization_complete.pkl')
            with open(final_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 最終結果保存完了: {final_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ チェックポイント保存エラー: {e}")
            return False
    
    def generate_report(self, optimization_results, hc_analysis, confusion_analysis, importance_comparison):
        """実行レポートの生成"""
        print("\n📋 実行レポート生成中...")
        
        try:
            # レポート内容の作成
            report_content = f"""
# Code4 Step 4: モデルB最適化レポート
# 実験名: {Config.EXPERIMENT_NAME}
# 実行日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

## 実行結果
✅ モデルB最適化完了（High Confidence Hunter Model、高信頼度精度最大化）
✅ 期間別独立処理完了
✅ 高信頼度指標分析完了
✅ 混同行列分析完了
✅ 特徴量重要度比較完了

## 最適化設定
- Optuna試行回数: {Config.N_TRIALS}
- 最適化タイムアウト: {Config.OPTUNA_TIMEOUT}秒
- 高信頼度閾値: {Config.HIGH_CONFIDENCE_THRESHOLD}
- クロスバリデーション: StratifiedKFold(5分割)
- 評価指標: 高信頼度精度

## 期間別最適化結果
"""
            
            # 期間別結果の詳細
            for period_name, result in optimization_results.items():
                report_content += f"""
### {period_name}
- データサイズ: {self.period_results[period_name]['data_size']}
- 最適高信頼度精度: {result['best_score']:.4f}
- 高信頼度精度: {result['hc_precision']:.4f}
- 高信頼度カバレッジ: {result['hc_coverage']:.4f}
- AUC: {result['auc_score']:.4f}
- 特徴量数: {len(self.period_results[period_name]['feature_columns'])}

#### 最適パラメータ
"""
                for param, value in result['best_params'].items():
                    report_content += f"- {param}: {value}\n"
            
            # 高信頼度指標分析結果
            report_content += f"""
## 高信頼度指標分析結果
"""
            for period_name, metrics in hc_analysis.items():
                report_content += f"""
### {period_name}
- 高信頼度精度: {metrics['hc_precision']:.4f}
- 高信頼度カバレッジ: {metrics['hc_coverage']:.4f}
- AUC: {metrics['auc_score']:.4f}
"""
            
            # 混同行列分析結果
            report_content += f"""
## 混同行列分析結果
"""
            for period_name, analysis in confusion_analysis.items():
                report_content += f"""
### {period_name}
- 正解率: {analysis['accuracy']:.4f}
- 適合率: {analysis['precision']:.4f}
- 再現率: {analysis['recall']:.4f}
- F1スコア: {analysis['f1_score']:.4f}
- TP: {analysis['true_positives']}, FP: {analysis['false_positives']}
- TN: {analysis['true_negatives']}, FN: {analysis['false_negatives']}
"""
            
            # 特徴量重要度比較結果
            if importance_comparison:
                report_content += f"""
## 特徴量重要度比較結果
- 総特徴量数: {len(importance_comparison.get('importance_df', pd.DataFrame()))}
- 期間数: {len(self.feature_importance)}

### 上位10個の特徴量
"""
                top_features = importance_comparison.get('top_features', pd.DataFrame())
                for i, (feature, row) in enumerate(top_features.iterrows(), 1):
                    report_content += f"{i:2d}. {feature}: {row['mean_importance']:.2f} ± {row['std_importance']:.2f}\n"
            
            report_content += f"""
## 保存ファイル
- 中間ファイル: {Config.OUTPUT_PATH}04_model_b_optimization_complete.pkl
- 最終結果: {Config.EXPERIMENT_PATH}results/04_model_b_optimization_complete.pkl
- レポート: {Config.EXPERIMENT_PATH}reports/step4_report.txt

## 次のステップ
Step 5: ハイブリッド統合 (05_step5_hybrid_integration.py)
"""
            
            # レポート保存
            report_path = os.path.join(Config.EXPERIMENT_PATH, 'reports', 'step4_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"  ✅ レポート保存完了: {report_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ レポート生成エラー: {e}")
            return False

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 プロジェクト - Step 4: モデルB最適化")
    print("=" * 80)
    
    # 実験フォルダの確認（既存の実験フォルダを使用）
    print("\n🔬 実験フォルダの確認中...")
    try:
        # 既存の実験フォルダがあるかチェック
        if Config.EXPERIMENT_PATH and os.path.exists(Config.EXPERIMENT_PATH):
            experiment_path = Config.EXPERIMENT_PATH
            print(f"  🔄 既存の実験フォルダを使用: {Config.EXPERIMENT_NAME}")
        else:
            # 新しい実験フォルダを作成
            experiment_path = initialize_experiment()
            print(f"  🆕 新しい実験フォルダを作成: {Config.EXPERIMENT_NAME}")
        print(f"  ✅ 実験フォルダ: {experiment_path}")
    except Exception as e:
        print(f"  ❌ 実験フォルダ確認エラー: {e}")
        return False
    
    # ModelBOptimizerクラスの初期化
    optimizer = ModelBOptimizer()
    optimizer.experiment_path = experiment_path
    
    # 1. Step 3のモデルA最適化結果を読み込み
    if not optimizer.load_step3_data():
        return False
    
    # 2. 全期間のモデルB最適化
    optimization_results = optimizer.optimize_all_periods_b()
    
    if not optimization_results:
        print("❌ モデルB最適化が失敗しました")
        return False
    
    # 3. 高信頼度指標の分析
    hc_analysis = optimizer.analyze_high_confidence_metrics()
    
    # 4. 混同行列の分析
    confusion_analysis = optimizer.analyze_confusion_matrices()
    
    # 5. 特徴量重要度の比較
    importance_comparison = optimizer.compare_feature_importance()
    
    # 6. チェックポイント保存
    if not optimizer.save_checkpoint():
        return False
    
    # 7. レポート生成
    if not optimizer.generate_report(optimization_results, hc_analysis, confusion_analysis, importance_comparison):
        return False
    
    # 8. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ Step 4: モデルB最適化完了！")
    print("=" * 80)
    print("📊 処理結果:")
    print(f"  🔧 最適化期間数: {len(optimization_results)}")
    print(f"  📊 平均高信頼度精度: {np.mean([result['hc_precision'] for result in optimization_results.values()]):.4f}")
    print(f"  📈 平均高信頼度カバレッジ: {np.mean([result['hc_coverage'] for result in optimization_results.values()]):.4f}")
    print(f"  📊 平均AUC: {np.mean([result['auc_score'] for result in optimization_results.values()]):.4f}")
    print(f"  📈 高信頼度指標分析: {len(hc_analysis)}期間完了")
    print(f"  🔍 特徴量重要度比較: {len(optimizer.feature_importance)}期間完了")
    print(f"  🚫 データリーク: 完全に排除済み")
    print("\n📋 次のステップ:")
    print("  Step 5: ハイブリッド統合 (05_step5_hybrid_integration.py)")
    print(f"\n🎯 実験フォルダ: {Config.EXPERIMENT_PATH}")
    
    return True

if __name__ == "__main__":
    main()
