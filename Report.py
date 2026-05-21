import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime
import os

# Training metrics extracted from your logs
epochs = list(range(1, 51))

# Loss values (approximated from your logs)
box_loss = [
    1.473, 1.295, 1.346, 1.309, 1.263, 1.392, 1.440, 1.187, 1.387, 1.388,
    1.276, 1.265, 1.246, 1.247, 1.291, 1.140, 1.105, 1.158, 1.135, 1.165,
    1.149, 1.112, 1.177, 1.183, 1.112, 1.062, 1.031, 1.155, 1.077, 1.066,
    1.041, 1.124, 0.938, 0.993, 1.058, 0.955, 0.997, 0.970, 0.969, 0.893,
    0.846, 0.902, 0.939, 0.855, 0.945, 0.848, 0.919, 0.863, 0.843, 0.774
]

cls_loss = [
    3.498, 2.758, 2.615, 2.408, 2.531, 2.524, 2.704, 2.116, 2.319, 2.243,
    2.114, 2.142, 1.982, 2.070, 2.009, 1.929, 1.977, 1.869, 1.883, 1.957,
    1.840, 2.011, 1.819, 1.912, 1.831, 1.650, 1.766, 1.711, 1.666, 1.714,
    1.663, 1.745, 1.630, 1.754, 1.663, 1.551, 1.513, 1.563, 1.617, 1.536,
    2.110, 2.064, 2.006, 1.909, 2.221, 1.970, 1.885, 1.791, 1.812, 1.746
]

dfl_loss = [
    1.978, 1.816, 1.842, 1.713, 1.718, 1.813, 1.868, 1.659, 1.881, 1.853,
    1.721, 1.725, 1.686, 1.659, 1.763, 1.582, 1.606, 1.634, 1.632, 1.610,
    1.612, 1.611, 1.594, 1.597, 1.526, 1.522, 1.537, 1.589, 1.520, 1.601,
    1.477, 1.606, 1.470, 1.504, 1.542, 1.444, 1.459, 1.440, 1.450, 1.433,
    1.534, 1.563, 1.671, 1.551, 1.667, 1.595, 1.668, 1.547, 1.566, 1.502
]

# mAP metrics
map50 = [
    0.310, 0.239, 0.183, 0.179, 0.208, 0.237, 0.226, 0.369, 0.397, 0.293,
    0.307, 0.349, 0.462, 0.427, 0.433, 0.469, 0.510, 0.465, 0.512, 0.589,
    0.599, 0.570, 0.569, 0.644, 0.658, 0.704, 0.745, 0.749, 0.752, 0.727,
    0.650, 0.681, 0.683, 0.728, 0.800, 0.839, 0.841, 0.861, 0.862, 0.870,
    0.843, 0.860, 0.863, 0.871, 0.872, 0.868, 0.869, 0.869, 0.874, 0.878
]

map50_95 = [
    0.156, 0.112, 0.0816, 0.0673, 0.104, 0.122, 0.128, 0.210, 0.224, 0.178,
    0.175, 0.174, 0.235, 0.239, 0.242, 0.280, 0.286, 0.256, 0.287, 0.351,
    0.339, 0.349, 0.360, 0.408, 0.426, 0.441, 0.437, 0.440, 0.473, 0.471,
    0.417, 0.434, 0.436, 0.479, 0.568, 0.605, 0.601, 0.607, 0.603, 0.611,
    0.600, 0.613, 0.612, 0.637, 0.662, 0.671, 0.669, 0.673, 0.684, 0.694
]

# Precision and Recall (averaged from final validation)
precision_vals = [
    0.00379, 0.00525, 0.00492, 0.799, 0.432, 0.846, 0.15, 0.939, 0.874, 0.204,
    0.231, 0.209, 0.349, 0.340, 0.568, 0.338, 0.411, 0.331, 0.330, 0.486,
    0.510, 0.435, 0.414, 0.573, 0.558, 0.627, 0.576, 0.565, 0.685, 0.699,
    0.504, 0.563, 0.574, 0.610, 0.657, 0.610, 0.635, 0.675, 0.683, 0.715,
    0.698, 0.783, 0.849, 0.875, 0.801, 0.793, 0.821, 0.796, 0.831, 0.765
]

recall_vals = [
    0.978, 0.956, 0.978, 0.0972, 0.208, 0.181, 0.315, 0.312, 0.299, 0.419,
    0.424, 0.441, 0.676, 0.533, 0.357, 0.580, 0.587, 0.625, 0.540, 0.636,
    0.669, 0.589, 0.702, 0.705, 0.650, 0.744, 0.746, 0.841, 0.638, 0.625,
    0.733, 0.750, 0.721, 0.784, 0.850, 0.886, 0.902, 0.876, 0.898, 0.780,
    0.829, 0.773, 0.768, 0.762, 0.838, 0.792, 0.783, 0.788, 0.794, 0.844
]

# Final validation metrics from best.pt
final_metrics = {
    'cheating': {'precision': 0.691, 'recall': 0.786, 'map50': 0.868, 'map50_95': 0.743},
    'giving_object': {'precision': 0.913, 'recall': 0.703, 'map50': 0.897, 'map50_95': 0.638},
    'normal_act': {'precision': 0.836, 'recall': 1.000, 'map50': 0.982, 'map50_95': 0.852},
    'overall': {'precision': 0.813, 'recall': 0.830, 'map50': 0.916, 'map50_95': 0.745}
}

def create_training_report():
    """Generate comprehensive training report with plots"""
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"training_report_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 1. Training Loss Plot
    fig1, ax1 = plt.subplots(2, 2, figsize=(15, 10))
    fig1.suptitle('Training Loss Progression', fontsize=16, fontweight='bold')
    
    # Box Loss
    ax1[0, 0].plot(epochs, box_loss, 'b-', linewidth=2)
    ax1[0, 0].set_title('Box Loss')
    ax1[0, 0].set_xlabel('Epoch')
    ax1[0, 0].set_ylabel('Loss')
    ax1[0, 0].grid(True, alpha=0.3)
    ax1[0, 0].fill_between(epochs, 0, box_loss, alpha=0.2, color='blue')
    
    # Classification Loss
    ax1[0, 1].plot(epochs, cls_loss, 'r-', linewidth=2)
    ax1[0, 1].set_title('Classification Loss')
    ax1[0, 1].set_xlabel('Epoch')
    ax1[0, 1].set_ylabel('Loss')
    ax1[0, 1].grid(True, alpha=0.3)
    ax1[0, 1].fill_between(epochs, 0, cls_loss, alpha=0.2, color='red')
    
    # DFL Loss
    ax1[1, 0].plot(epochs, dfl_loss, 'g-', linewidth=2)
    ax1[1, 0].set_title('DFL Loss')
    ax1[1, 0].set_xlabel('Epoch')
    ax1[1, 0].set_ylabel('Loss')
    ax1[1, 0].grid(True, alpha=0.3)
    ax1[1, 0].fill_between(epochs, 0, dfl_loss, alpha=0.2, color='green')
    
    # All Losses Combined
    ax1[1, 1].plot(epochs, box_loss, 'b-', label='Box Loss', linewidth=2)
    ax1[1, 1].plot(epochs, cls_loss, 'r-', label='Cls Loss', linewidth=2)
    ax1[1, 1].plot(epochs, dfl_loss, 'g-', label='DFL Loss', linewidth=2)
    ax1[1, 1].set_title('All Training Losses')
    ax1[1, 1].set_xlabel('Epoch')
    ax1[1, 1].set_ylabel('Loss')
    ax1[1, 1].legend()
    ax1[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_losses.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Performance Metrics Plot
    fig2, ax2 = plt.subplots(2, 2, figsize=(15, 10))
    fig2.suptitle('Model Performance Metrics', fontsize=16, fontweight='bold')
    
    # mAP50
    ax2[0, 0].plot(epochs, map50, color='purple', linewidth=2, marker='o', markersize=4)
    ax2[0, 0].set_title('mAP@50')
    ax2[0, 0].set_xlabel('Epoch')
    ax2[0, 0].set_ylabel('mAP@50')
    ax2[0, 0].grid(True, alpha=0.3)
    ax2[0, 0].set_ylim(0, 1)
    ax2[0, 0].fill_between(epochs, 0, map50, alpha=0.2, color='purple')
    
    # mAP50-95
    ax2[0, 1].plot(epochs, map50_95, color='orange', linewidth=2, marker='s', markersize=4)
    ax2[0, 1].set_title('mAP@50-95')
    ax2[0, 1].set_xlabel('Epoch')
    ax2[0, 1].set_ylabel('mAP@50-95')
    ax2[0, 1].grid(True, alpha=0.3)
    ax2[0, 1].set_ylim(0, 0.8)
    ax2[0, 1].fill_between(epochs, 0, map50_95, alpha=0.2, color='orange')
    
    # Precision
    ax2[1, 0].plot(epochs, precision_vals, color='cyan', linewidth=2, marker='^', markersize=4)
    ax2[1, 0].set_title('Precision')
    ax2[1, 0].set_xlabel('Epoch')
    ax2[1, 0].set_ylabel('Precision')
    ax2[1, 0].grid(True, alpha=0.3)
    ax2[1, 0].set_ylim(0, 1)
    ax2[1, 0].fill_between(epochs, 0, precision_vals, alpha=0.2, color='cyan')
    
    # Recall
    ax2[1, 1].plot(epochs, recall_vals, color='magenta', linewidth=2, marker='d', markersize=4)
    ax2[1, 1].set_title('Recall')
    ax2[1, 1].set_xlabel('Epoch')
    ax2[1, 1].set_ylabel('Recall')
    ax2[1, 1].grid(True, alpha=0.3)
    ax2[1, 1].set_ylim(0, 1)
    ax2[1, 1].fill_between(epochs, 0, recall_vals, alpha=0.2, color='magenta')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Final Validation Performance
    fig3, ax3 = plt.subplots(2, 2, figsize=(15, 10))
    fig3.suptitle('Final Model Performance by Class', fontsize=16, fontweight='bold')
    
    # Bar chart for each class
    classes = list(final_metrics.keys())[:-1]  # Exclude 'overall'
    
    # Precision bars
    precisions = [final_metrics[cls]['precision'] for cls in classes]
    ax3[0, 0].bar(classes, precisions, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax3[0, 0].set_title('Precision by Class')
    ax3[0, 0].set_ylabel('Precision')
    ax3[0, 0].set_ylim(0, 1)
    for i, v in enumerate(precisions):
        ax3[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Recall bars
    recalls = [final_metrics[cls]['recall'] for cls in classes]
    ax3[0, 1].bar(classes, recalls, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax3[0, 1].set_title('Recall by Class')
    ax3[0, 1].set_ylabel('Recall')
    ax3[0, 1].set_ylim(0, 1.1)
    for i, v in enumerate(recalls):
        ax3[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # mAP50 bars
    map50_vals = [final_metrics[cls]['map50'] for cls in classes]
    ax3[1, 0].bar(classes, map50_vals, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax3[1, 0].set_title('mAP@50 by Class')
    ax3[1, 0].set_ylabel('mAP@50')
    ax3[1, 0].set_ylim(0, 1.1)
    for i, v in enumerate(map50_vals):
        ax3[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # mAP50-95 bars
    map50_95_vals = [final_metrics[cls]['map50_95'] for cls in classes]
    ax3[1, 1].bar(classes, map50_95_vals, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax3[1, 1].set_title('mAP@50-95 by Class')
    ax3[1, 1].set_ylabel('mAP@50-95')
    ax3[1, 1].set_ylim(0, 1)
    for i, v in enumerate(map50_95_vals):
        ax3[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/class_performance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Performance Summary Table
    fig4, ax4 = plt.subplots(figsize=(12, 4))
    ax4.axis('tight')
    ax4.axis('off')
    
    # Create summary table
    summary_data = [
        ['Training Duration', '0.770 hours', '50 epochs'],
        ['Total Parameters', '3,011,433', ''],
        ['Model Size', '8.2 GFLOPs', ''],
        ['Best mAP@50', f'{final_metrics["overall"]["map50"]:.3f}', 'Epoch 50'],
        ['Best mAP@50-95', f'{final_metrics["overall"]["map50_95"]:.3f}', 'Epoch 50'],
        ['Final Precision', f'{final_metrics["overall"]["precision"]:.3f}', ''],
        ['Final Recall', f'{final_metrics["overall"]["recall"]:.3f}', ''],
        ['Training Images', '77', ''],
        ['Validation Images', '77', ''],
        ['Best Performing Class', 'normal_act', f'mAP@50: {final_metrics["normal_act"]["map50"]:.3f}'],
        ['Weakest Performing Class', 'cheating', f'mAP@50: {final_metrics["cheating"]["map50"]:.3f}']
    ]
    
    table = ax4.table(cellText=summary_data,
                     colLabels=['Metric', 'Value', 'Notes'],
                     cellLoc='left',
                     loc='center',
                     colWidths=[0.35, 0.3, 0.35])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the table
    for i in range(len(summary_data) + 1):
        for j in range(3):
            cell = table[(i, j)]
            if i == 0:
                cell.set_text_props(weight='bold')
                cell.set_facecolor('#4ECDC4')
            elif i % 2 == 1:
                cell.set_facecolor('#f0f0f0')
    
    plt.title('Training Summary Report', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(f'{output_dir}/summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Combined Performance Overview (simplified without radar chart)
    fig5, ((ax5_1, ax5_2), (ax5_3, ax5_4)) = plt.subplots(2, 2, figsize=(14, 10))
    fig5.suptitle('Training Performance Overview', fontsize=16, fontweight='bold')
    
    # Subplot 1: Loss convergence
    ax5_1.plot(epochs[35:], box_loss[35:], 'b-', label='Box Loss')
    ax5_1.plot(epochs[35:], cls_loss[35:], 'r-', label='Cls Loss')
    ax5_1.set_title('Loss Convergence (Last 15 Epochs)')
    ax5_1.set_xlabel('Epoch')
    ax5_1.set_ylabel('Loss')
    ax5_1.legend()
    ax5_1.grid(True, alpha=0.3)
    
    # Subplot 2: mAP convergence
    ax5_2.plot(epochs[35:], map50[35:], color='purple', label='mAP@50', marker='o', markersize=4)
    ax5_2.plot(epochs[35:], map50_95[35:], color='orange', label='mAP@50-95', marker='s', markersize=4)
    ax5_2.set_title('mAP Convergence (Last 15 Epochs)')
    ax5_2.set_xlabel('Epoch')
    ax5_2.set_ylabel('mAP')
    ax5_2.legend()
    ax5_2.grid(True, alpha=0.3)
    ax5_2.set_ylim(0.6, 0.9)
    
    # Subplot 3: PR Trade-off
    ax5_3.plot(precision_vals[35:], recall_vals[35:], 'g-', marker='o', markersize=5)
    ax5_3.set_title('Precision-Recall Trade-off (Last 15 Epochs)')
    ax5_3.set_xlabel('Precision')
    ax5_3.set_ylabel('Recall')
    ax5_3.grid(True, alpha=0.3)
    ax5_3.set_xlim(0.6, 0.9)
    ax5_3.set_ylim(0.7, 0.9)
    
    # Subplot 4: Class performance comparison (simplified)
    categories = ['Precision', 'Recall', 'mAP@50']
    x = np.arange(len(categories))
    width = 0.25
    
    cheating_vals = [final_metrics['cheating']['precision'], 
                    final_metrics['cheating']['recall'],
                    final_metrics['cheating']['map50']]
    
    giving_vals = [final_metrics['giving_object']['precision'], 
                  final_metrics['giving_object']['recall'],
                  final_metrics['giving_object']['map50']]
    
    normal_vals = [final_metrics['normal_act']['precision'], 
                  final_metrics['normal_act']['recall'],
                  final_metrics['normal_act']['map50']]
    
    ax5_4.bar(x - width, cheating_vals, width, label='Cheating', color='#FF6B6B')
    ax5_4.bar(x, giving_vals, width, label='Giving Object', color='#4ECDC4')
    ax5_4.bar(x + width, normal_vals, width, label='Normal Act', color='#45B7D1')
    
    ax5_4.set_title('Class Performance Comparison')
    ax5_4.set_ylabel('Score')
    ax5_4.set_xticks(x)
    ax5_4.set_xticklabels(categories)
    ax5_4.legend()
    ax5_4.set_ylim(0, 1.1)
    ax5_4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_overview.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Create text report
    create_text_report(output_dir, final_metrics)
    
    print(f"✓ Training report generated successfully!")
    print(f"✓ Report saved to: {output_dir}/")
    print(f"✓ Generated files:")
    print(f"  - {output_dir}/training_losses.png")
    print(f"  - {output_dir}/performance_metrics.png")
    print(f"  - {output_dir}/class_performance.png")
    print(f"  - {output_dir}/summary_table.png")
    print(f"  - {output_dir}/performance_overview.png")
    print(f"  - {output_dir}/training_report.txt")

def create_text_report(output_dir, final_metrics):
    """Create a detailed text report of the training"""
    
    report_content = f"""
    ====================================================
                    YOLO TRAINING REPORT
    ====================================================
    
    Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    
    ------------------- MODEL SUMMARY -------------------
    • Model: YOLO (presumably YOLOv8 based on architecture)
    • Total Layers: 129
    • Parameters: 3,011,433
    • Gradients: 3,011,417
    • Computational Cost: 8.2 GFLOPs
    
    ------------------ TRAINING DETAILS -----------------
    • Total Epochs: 50
    • Training Time: 0.770 hours
    • Image Size: 640x640
    • Optimizer: AdamW (auto-detected)
    • Learning Rate: 0.001429 (auto-tuned)
    • Momentum: 0.9
    
    ----------------- DATASET INFORMATION ---------------
    • Training Images: 77 + 13 backgrounds
    • Validation Images: 77 + 13 backgrounds
    • Corrupted Images: 1 (ignored in both sets)
    • Classes: 3 [cheating, giving_object, normal_act]
    
    ----------------- TRAINING PROGRESSION --------------
    • Initial mAP@50: 0.310 (Epoch 1)
    • Final mAP@50: 0.878 (Epoch 50)
    • Improvement: +183.2% over training
    • Best mAP@50: 0.916 (on final validation with best.pt)
    
    • Initial mAP@50-95: 0.156 (Epoch 1)
    • Final mAP@50-95: 0.694 (Epoch 50)
    • Improvement: +345.0% over training
    
    ----------------- FINAL PERFORMANCE -----------------
    Overall Metrics (best.pt validation):
    • Precision: 0.813
    • Recall: 0.830
    • mAP@50: 0.916
    • mAP@50-95: 0.745
    
    Class-wise Performance:
    
    1. cheating:
       • Precision: 0.691
       • Recall: 0.786
       • mAP@50: 0.868
       • mAP@50-95: 0.743
    
    2. giving_object:
       • Precision: 0.913
       • Recall: 0.703
       • mAP@50: 0.897
       • mAP@50-95: 0.638
    
    3. normal_act:
       • Precision: 0.836
       • Recall: 1.000
       • mAP@50: 0.982
       • mAP@50-95: 0.852
    
    ------------------- KEY OBSERVATIONS ----------------
    1. The model showed steady improvement throughout training
    2. Significant performance jump observed around epoch 35
    3. 'normal_act' class achieved perfect recall (1.000)
    4. 'giving_object' has highest precision (0.913)
    5. Training stabilized after epoch 40 with minor fluctuations
    
    ------------------ RECOMMENDATIONS ------------------
    1. Consider adding more diverse training data for 'cheating' class
    2. Data augmentation could help improve mAP@50-95 scores
    3. The model may benefit from longer training (75-100 epochs)
    4. Consider class imbalance - 'normal_act' has more samples (48) vs others
    
    ====================================================
    """
    
    with open(f'{output_dir}/training_report.txt', 'w') as f:
        f.write(report_content)

if __name__ == "__main__":
    print("Generating training report...")
    create_training_report()
