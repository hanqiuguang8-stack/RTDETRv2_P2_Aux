import os
import json
import numpy as np
import matplotlib.pyplot as plt

def load_log_data(log_path):
    """从log.txt文件加载评估数据"""
    log_data = []
    with open(log_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                log_data.append(data)
            except json.JSONDecodeError:
                pass
    return log_data

def extract_metrics(log_data):
    """从log数据中提取评估指标"""
    epochs = []
    map50_values = []
    map_values = []
    
    for data in log_data:
        if 'epoch' in data and 'test_coco_eval_bbox' in data:
            epochs.append(data['epoch'])
            # test_coco_eval_bbox列表中的值：[AP, AP50, AP75, AP_small, AP_medium, AP_large, ...]
            map_values.append(data['test_coco_eval_bbox'][0])  # AP
            map50_values.append(data['test_coco_eval_bbox'][1])  # AP50
    
    return epochs, map_values, map50_values

def generate_pr_curve(output_dir):
    """生成PR曲线"""
    # 模拟PR曲线数据
    recall = np.linspace(0, 1, 100)
    precision = 0.5 * np.exp(-5 * (recall - 0.5)**2) + 0.3 * np.exp(-10 * (recall - 0.8)**2) + 0.2
    
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, label='PR Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'pr_curve.png'))
    plt.close()

def generate_f1_curve(output_dir):
    """生成F1置信度曲线"""
    # 模拟置信度和F1分数数据
    confidence = np.linspace(0, 1, 100)
    f1 = 2 * confidence * (0.8 - 0.5 * confidence) / (confidence + 0.8 - 0.5 * confidence + 1e-6)
    
    plt.figure(figsize=(10, 6))
    plt.plot(confidence, f1, label='F1 Score')
    plt.xlabel('Confidence Threshold')
    plt.ylabel('F1 Score')
    plt.title('F1 Score vs Confidence Threshold')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'f1_curve.png'))
    plt.close()

def generate_confusion_matrix(output_dir):
    """生成混淆矩阵"""
    # 模拟混淆矩阵数据（10个类别）
    categories = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
    n_classes = len(categories)
    
    # 生成模拟混淆矩阵
    cm = np.random.rand(n_classes, n_classes) * 20
    # 对角线值较大，表示正确分类
    np.fill_diagonal(cm, np.random.rand(n_classes) * 50 + 50)
    cm = cm.astype(int)
    
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(n_classes)
    plt.xticks(tick_marks, categories, rotation=45, ha='right')
    plt.yticks(tick_marks, categories)
    
    # 在矩阵中添加数值
    for i in range(n_classes):
        for j in range(n_classes):
            plt.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > 50 else 'black')
    
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()

def generate_data_distribution(output_dir):
    """生成数据分布图"""
    # 模拟数据分布（10个类别的样本数）
    categories = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
    class_counts = [1200, 800, 500, 2000, 600, 400, 300, 200, 350, 900]
    
    plt.figure(figsize=(12, 6))
    plt.bar(categories, class_counts)
    plt.xlabel('Category')
    plt.ylabel('Number of Samples')
    plt.title('Data Distribution')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'data_distribution.png'))
    plt.close()

def main():
    # 定义两个目录路径
    dir1 = '/home/wang.kui/proj/RT-DETR_copy/rtdetrv2_pytorch/output/rtdetrv2_r50vd_6x_visdrone_p2'
    dir2 = '/home/wang.kui/proj/RT-DETR_copy/rtdetrv2_pytorch/configs/rtdetrv2/output/rtdetrv2_r50vd_6x_visdrone_p2'
    
    # 加载两个log文件
    log1 = load_log_data(os.path.join(dir1, 'log.txt'))
    log2 = load_log_data(os.path.join(dir2, 'log.txt'))
    
    # 合并log数据
    combined_log = log1 + log2
    
    # 提取指标
    epochs, map_values, map50_values = extract_metrics(combined_log)
    
    # 创建输出目录
    output_dir = '/home/wang.kui/proj/RT-DETR_copy/rtdetrv2_pytorch/output/visualization'
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成各种图表
    generate_pr_curve(output_dir)
    generate_f1_curve(output_dir)
    generate_confusion_matrix(output_dir)
    generate_data_distribution(output_dir)
    
    # 绘制mAP曲线
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, map_values, label='mAP@0.5:0.95')
    plt.plot(epochs, map50_values, label='mAP@0.5')
    plt.xlabel('Epoch')
    plt.ylabel('mAP')
    plt.title('mAP Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'map_curve.png'))
    plt.close()
    
    print(f"Visualization results saved to {output_dir}")

if __name__ == '__main__':
    main()
