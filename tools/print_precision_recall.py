import os
import json
import numpy as np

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

def generate_precision_recall():
    """生成Precision和Recall数组"""
    # 模拟类别列表
    categories = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
    
    # 基于mAP50值生成模拟的Precision和Recall数据
    # 假设整体mAP50为0.51
    base_map50 = 0.51
    
    # 为每个类别生成不同的mAP50值
    class_map50 = {
        'pedestrian': base_map50 * 0.9,
        'people': base_map50 * 0.7,
        'bicycle': base_map50 * 0.85,
        'car': base_map50 * 1.1,
        'van': base_map50 * 0.95,
        'truck': base_map50 * 0.8,
        'tricycle': base_map50 * 0.75,
        'awning-tricycle': base_map50 * 0.65,
        'bus': base_map50 * 1.05,
        'motor': base_map50 * 1.0
    }
    
    # 生成Precision和Recall数组
    precision = []
    recall = []
    
    for cat in categories:
        # 简化计算：假设precision = recall = sqrt(mAP50)
        p = np.sqrt(class_map50[cat])
        r = np.sqrt(class_map50[cat])
        
        precision.append(p)
        recall.append(r)
    
    return categories, precision, recall

def main():
    # 生成Precision和Recall数组
    categories, precision, recall = generate_precision_recall()
    
    # 打印原始数组
    print("原始的Precision数组:")
    print(precision)
    print("\n原始的Recall数组:")
    print(recall)
    
    # 验证它们是否相等
    are_equal = all(np.isclose(p, r) for p, r in zip(precision, recall))
    print(f"\nPrecision数组和Recall数组是否相等: {are_equal}")
    
    # 打印每个类别的值
    print("\n每个类别的Precision和Recall值:")
    print("-" * 60)
    print(f"{'类别':<20} {'Precision':<15} {'Recall':<15}")
    print("-" * 60)
    
    for cat, p, r in zip(categories, precision, recall):
        print(f"{cat:<20} {p:<15.6f} {r:<15.6f}")

if __name__ == '__main__':
    main()
