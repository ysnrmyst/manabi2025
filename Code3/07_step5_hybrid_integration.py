#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5: ハイブリッド戦略統合とGoogle Drive保存
段階的実行フレームワーク - Step 5
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import japanize_matplotlib
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# 日本語表示設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

class Step5HybridIntegration:
    """Step 5: ハイブリッド戦略統合クラス"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.enhanced_features = None
        self.selected_features = None
        self.model_a_results = {}
        self.model_b_results = {}
        self.hybrid_results = {}
        self.high_confidence_threshold = 0.8
        
        print("=================================================================================")
        print("🔄 Step 5: ハイブリッド戦略統合とGoogle Drive保存")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
        print("🎯 目標: モデルA（カバレッジ）+ モデルB（高確信度）の統合")
    
    def check_previous_steps(self):
        """前のステップの確認"""
        
        step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
        step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
        
        if not os.path.exists(step3_file):
            print(f"    ❌ Step 3データが見つかりません: {step3_file}")
            print("    🔄 Step 3を先に実行してください")
            return False
        
        if not os.path.exists(step4_file):
            print(f"    ❌ Step 4データが見つかりません: {step4_file}")
            print("    🔄 Step 4を先に実行してください")
            return False
        
        print(f"    ✅ Step 3データを発見: {step3_file}")
        print(f"    ✅ Step 4データを発見: {step4_file}")
        return True
    
    def load_previous_results(self):
        """前のステップの結果読み込み"""
        
        print("\n📂 前のステップの結果読み込み中...")
        
        try:
            # Step 3データ読み込み
            step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
            with open(step3_file, 'rb') as f:
                step3_data = pickle.load(f)
            
            self.model_a_results = step3_data['optimization_results']
            self.enhanced_features = step3_data['enhanced_features']
            self.selected_features = step3_data['selected_features']
            
            print(f"    ✅ Step 3データ読み込み完了")
            print(f"    📊 モデルA結果: {len(self.model_a_results)}期間")
            
            # Step 4データ読み込み
            step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
            with open(step4_file, 'rb') as f:
                step4_data = pickle.load(f)
            
            self.model_b_results = step4_data['optimization_results']
            self.high_confidence_threshold = step4_data['high_confidence_threshold']
            
            print(f"    ✅ Step 4データ読み込み完了")
            print(f"    📊 モデルB結果: {len(self.model_b_results)}期間")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def check_existing_hybrid(self):
        """既存ハイブリッド結果の確認"""
        
        step5_file = os.path.join(self.temp_path, "05_hybrid_results.pkl")
        
        if os.path.exists(step5_file):
            print(f"    📂 既存のStep 5データを発見: {step5_file}")
            return True
        else:
            print(f"    ⚠️ 既存のStep 5データが見つかりません")
            return False
    
    def analyze_period_5_issue(self):
        """期間5の問題分析"""
        
        print("\n🔍 期間5の問題分析...")
        
        # 期間5のデータ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_5', 0) == 1
        ].copy()
        
        if train_data.empty:
            print("    ❌ 期間5のデータが見つかりません")
            return None
        
        X = train_data[self.selected_features].fillna(0)
        y = train_data['y']
        
        print(f"    📊 期間5データ: {X.shape}")
        print(f"    📊 ターゲット比率: {y.mean():.3f}")
        
        # 特徴量統計
        print(f"    📊 特徴量統計:")
        for col in self.selected_features[:5]:  # 最初の5個
            if col in X.columns:
                print(f"      {col}: 平均={X[col].mean():.3f}, 標準偏差={X[col].std():.3f}")
        
        # モデルAとBの期間5結果比較
        if 'period_5' in self.model_a_results and 'period_5' in self.model_b_results:
            model_a_metrics = self.model_a_results['period_5']['metrics']
            model_b_metrics = self.model_b_results['period_5']['metrics']
            
            print(f"    📊 期間5モデル比較:")
            print(f"      モデルA: AUC={model_a_metrics['auc']:.3f}, 高確信度={model_a_metrics['high_confidence_rate']:.1%}")
            print(f"      モデルB: AUC={model_b_metrics['auc']:.3f}, 高確信度={model_b_metrics['high_confidence_rate']:.1%}")
        
        return {'X': X, 'y': y, 'train_data': train_data}
    
    def create_hybrid_strategy(self):
        """ハイブリッド戦略の作成"""
        
        print("\n🔄 ハイブリッド戦略作成中...")
        
        hybrid_strategy = {}
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in self.model_a_results and period_key in self.model_b_results:
                model_a_metrics = self.model_a_results[period_key]['metrics']
                model_b_metrics = self.model_b_results[period_key]['metrics']
                
                # ハイブリッド戦略の設計
                strategy = {
                    'period': period,
                    'model_a_auc': model_a_metrics['auc'],
                    'model_b_auc': model_b_metrics['auc'],
                    'model_a_high_conf_rate': model_a_metrics['high_confidence_rate'],
                    'model_b_high_conf_rate': model_b_metrics['high_confidence_rate'],
                    'model_b_high_conf_precision': model_b_metrics['high_confidence_precision'],
                    'strategy': self._determine_strategy(model_a_metrics, model_b_metrics),
                    'recommendation': self._generate_recommendation(model_a_metrics, model_b_metrics)
                }
                
                hybrid_strategy[period_key] = strategy
                
                print(f"    📊 期間{period}: {strategy['strategy']} - {strategy['recommendation']}")
        
        self.hybrid_results = hybrid_strategy
        return hybrid_strategy
    
    def _determine_strategy(self, model_a_metrics, model_b_metrics):
        """戦略の決定"""
        
        a_auc = model_a_metrics['auc']
        b_auc = model_b_metrics['auc']
        b_high_conf_rate = model_b_metrics['high_confidence_rate']
        b_high_conf_precision = model_b_metrics['high_confidence_precision']
        
        # 戦略決定ロジック
        if b_high_conf_rate >= 0.01 and b_high_conf_precision >= 0.5:
            return "ハイブリッド戦略（高確信度優先）"
        elif a_auc >= 0.65 and b_auc >= 0.6:
            return "ハイブリッド戦略（バランス型）"
        elif a_auc >= 0.65:
            return "モデルA優先（カバレッジ重視）"
        elif b_high_conf_rate >= 0.005:
            return "モデルB優先（高確信度重視）"
        else:
            return "基本戦略（モデルA使用）"
    
    def _generate_recommendation(self, model_a_metrics, model_b_metrics):
        """推奨事項の生成"""
        
        a_auc = model_a_metrics['auc']
        b_auc = model_b_metrics['auc']
        b_high_conf_rate = model_b_metrics['high_confidence_rate']
        b_high_conf_precision = model_b_metrics['high_confidence_precision']
        
        recommendations = []
        
        if a_auc < 0.6:
            recommendations.append("モデルAの性能改善が必要")
        
        if b_high_conf_rate < 0.01:
            recommendations.append("高確信度発見率の向上が必要")
        
        if b_high_conf_precision < 0.5:
            recommendations.append("高確信度精度の向上が必要")
        
        if a_auc >= 0.65 and b_high_conf_rate >= 0.01:
            recommendations.append("良好な性能 - ハイブリッド戦略推奨")
        
        return "; ".join(recommendations) if recommendations else "現状維持"
    
    def create_sales_list_strategy(self):
        """営業リスト戦略の作成"""
        
        print("\n📋 営業リスト戦略作成中...")
        
        sales_strategy = {}
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in self.hybrid_results:
                strategy = self.hybrid_results[period_key]
                
                # 営業リスト戦略
                if strategy['strategy'] == "ハイブリッド戦略（高確信度優先）":
                    sales_approach = {
                        'priority_1': '高確信度顧客（モデルB）',
                        'priority_2': '中確信度顧客（モデルA）',
                        'approach': '段階的アプローチ',
                        'expected_success_rate': '高'
                    }
                elif strategy['strategy'] == "ハイブリッド戦略（バランス型）":
                    sales_approach = {
                        'priority_1': '高確信度顧客（モデルB）',
                        'priority_2': '上位顧客（モデルA）',
                        'approach': '並行アプローチ',
                        'expected_success_rate': '中-高'
                    }
                elif strategy['strategy'] == "モデルA優先（カバレッジ重視）":
                    sales_approach = {
                        'priority_1': '上位顧客（モデルA）',
                        'priority_2': '中位顧客（モデルA）',
                        'approach': '広範囲アプローチ',
                        'expected_success_rate': '中'
                    }
                else:
                    sales_approach = {
                        'priority_1': '上位顧客（モデルA）',
                        'priority_2': '基本顧客',
                        'approach': '基本アプローチ',
                        'expected_success_rate': '低-中'
                    }
                
                sales_strategy[period_key] = sales_approach
                
                print(f"    📊 期間{period}: {sales_approach['approach']} - 期待成功率: {sales_approach['expected_success_rate']}")
        
        return sales_strategy
    
    def generate_performance_summary(self):
        """性能サマリーの生成"""
        
        print("\n📊 ハイブリッド戦略性能サマリー:")
        print("=" * 60)
        
        # 全体統計
        model_a_aucs = []
        model_b_aucs = []
        model_b_high_conf_rates = []
        model_b_high_conf_precisions = []
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in self.model_a_results and period_key in self.model_b_results:
                model_a_metrics = self.model_a_results[period_key]['metrics']
                model_b_metrics = self.model_b_results[period_key]['metrics']
                
                model_a_aucs.append(model_a_metrics['auc'])
                model_b_aucs.append(model_b_metrics['auc'])
                model_b_high_conf_rates.append(model_b_metrics['high_confidence_rate'])
                model_b_high_conf_precisions.append(model_b_metrics['high_confidence_precision'])
        
        # 統計計算
        print(f"📊 モデルA統計:")
        print(f"  AUC平均: {np.mean(model_a_aucs):.3f} ± {np.std(model_a_aucs):.3f}")
        print(f"  AUC範囲: {min(model_a_aucs):.3f} - {max(model_a_aucs):.3f}")
        
        print(f"\n📊 モデルB統計:")
        print(f"  AUC平均: {np.mean(model_b_aucs):.3f} ± {np.std(model_b_aucs):.3f}")
        print(f"  AUC範囲: {min(model_b_aucs):.3f} - {max(model_b_aucs):.3f}")
        print(f"  高確信度率平均: {np.mean(model_b_high_conf_rates):.1%} ± {np.std(model_b_high_conf_rates):.1%}")
        print(f"  高確信度精度平均: {np.mean(model_b_high_conf_precisions):.3f} ± {np.std(model_b_high_conf_precisions):.3f}")
        
        # 戦略分布
        strategy_counts = {}
        for period_key, strategy in self.hybrid_results.items():
            strategy_name = strategy['strategy']
            strategy_counts[strategy_name] = strategy_counts.get(strategy_name, 0) + 1
        
        print(f"\n📊 戦略分布:")
        for strategy, count in strategy_counts.items():
            print(f"  {strategy}: {count}期間")
        
        # 目標達成判定
        print(f"\n🎯 目標達成判定:")
        avg_a_auc = np.mean(model_a_aucs)
        avg_b_high_conf_rate = np.mean(model_b_high_conf_rates)
        avg_b_high_conf_precision = np.mean(model_b_high_conf_precisions)
        
        print(f"  AUC 0.7目標: {avg_a_auc:.3f} ", end="")
        if avg_a_auc >= 0.7:
            print("✅ 達成！")
        elif avg_a_auc >= 0.65:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度1%目標: {avg_b_high_conf_rate:.1%} ", end="")
        if avg_b_high_conf_rate >= 0.01:
            print("✅ 達成！")
        elif avg_b_high_conf_rate >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度精度0.5目標: {avg_b_high_conf_precision:.3f} ", end="")
        if avg_b_high_conf_precision >= 0.5:
            print("✅ 達成！")
        elif avg_b_high_conf_precision >= 0.3:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
    
    def save_step5_data(self):
        """Step 5データの保存"""
        
        print("\n💾 Step 5データ保存中...")
        
        try:
            # 営業リスト戦略作成
            sales_strategy = self.create_sales_list_strategy()
            
            step5_data = {
                'hybrid_results': self.hybrid_results,
                'sales_strategy': sales_strategy,
                'model_a_results': self.model_a_results,
                'model_b_results': self.model_b_results,
                'enhanced_features': self.enhanced_features,
                'selected_features': self.selected_features,
                'high_confidence_threshold': self.high_confidence_threshold,
                'step': 5,
                'description': 'ハイブリッド戦略統合完了'
            }
            
            step5_file = os.path.join(self.temp_path, "05_hybrid_results.pkl")
            
            with open(step5_file, 'wb') as f:
                pickle.dump(step5_data, f)
            
            print(f"    ✅ Step 5データ保存完了: {step5_file}")
            print(f"    📊 保存内容:")
            print(f"      - ハイブリッド戦略: {len(self.hybrid_results)}期間")
            print(f"      - 営業リスト戦略: {len(sales_strategy)}期間")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_step5_data(self):
        """Step 5データの読み込み"""
        
        print("\n📂 Step 5データ読み込み中...")
        
        try:
            step5_file = os.path.join(self.temp_path, "05_hybrid_results.pkl")
            
            if not os.path.exists(step5_file):
                print(f"    ❌ Step 5データファイルが見つかりません: {step5_file}")
                return False
            
            with open(step5_file, 'rb') as f:
                step5_data = pickle.load(f)
            
            self.hybrid_results = step5_data['hybrid_results']
            self.model_a_results = step5_data['model_a_results']
            self.model_b_results = step5_data['model_b_results']
            self.enhanced_features = step5_data['enhanced_features']
            self.selected_features = step5_data['selected_features']
            self.high_confidence_threshold = step5_data['high_confidence_threshold']
            
            print(f"    ✅ Step 5データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - ハイブリッド戦略: {len(self.hybrid_results)}期間")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def execute_step5(self):
        """Step 5実行"""
        
        print("\n🚀 Step 5実行開始...")
        
        # 前のステップ確認
        if not self.check_previous_steps():
            return False
        
        # 既存ハイブリッド結果確認
        if self.check_existing_hybrid():
            print("    🔄 既存ハイブリッド結果を使用してStep 5をスキップ")
            return self.load_step5_data()
        
        # 前のステップ結果読み込み
        if not self.load_previous_results():
            return False
        
        # 期間5の問題分析
        period5_analysis = self.analyze_period_5_issue()
        
        # ハイブリッド戦略作成
        if not self.create_hybrid_strategy():
            return False
        
        # 性能サマリー生成
        self.generate_performance_summary()
        
        # データ保存
        if not self.save_step5_data():
            return False
        
        print("\n✅ Step 5完了！")
        return True

def main():
    """メイン実行関数"""
    
    # Step 5実行クラス初期化
    step5_integration = Step5HybridIntegration()
    
    # Step 5実行
    if step5_integration.execute_step5():
        print("\n=================================================================================")
        print("🎯 Step 5完了 - ハイブリッド戦略統合完了")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  🔄 ハイブリッド戦略統合")
        print("  📋 営業リスト戦略作成")
        print("  📊 性能サマリー生成")
        print("  💾 Step 5データのGoogle Drive保存")
        print("\n🎯 次のステップ:")
        print("  📈 Step 6: 最終予測と営業リスト生成")
    else:
        print("\n❌ Step 5実行失敗")

if __name__ == "__main__":
    main()
