import os
import time
import cv2
import glob
from datetime import datetime
from flask import Flask, request, render_template, jsonify, Response
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# 确保上传目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 可用模型配置
AVAILABLE_MODELS = {
    'helmet_detection': {
        'path': 'models/shel5k_yolov8n_best.pt',
        'name': '头盔检测模型',
        'classes': {
            0: 'helmet',
            1: 'head', 
            2: 'head_with_helmet',
            3: 'person_with_helmet',
            4: 'person_without_helmet',
            5: 'face'
        }
    },
    'yolov8n': {
        'path': 'models/yolov8n.pt',
        'name': '通用物体检测(YOLOv8n)',
        'classes': {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
            6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
            11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
            16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
            22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
            27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
            32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
            36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
            40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
            45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
            50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
            55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
            60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
            65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
            69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
            74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
            79: 'toothbrush'
        }
    }
}

# 当前使用的模型和配置
current_model_key = 'helmet_detection'  # 默认使用头盔检测模型
current_model = None
current_classes = {}
selected_classes = set()  # 用户选择的类别ID集合，空集表示显示所有类别
confidence_threshold = 0.25  # 置信度阈值，默认0.25

def load_model(model_key):
    """加载指定的模型"""
    global current_model, current_classes, current_model_key
    
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"未知模型: {model_key}")
    
    model_config = AVAILABLE_MODELS[model_key]
    try:
        current_model = YOLO(model_config['path'])
        current_classes = model_config['classes']
        current_model_key = model_key
        print(f"成功加载模型: {model_config['name']}")
        return True
    except Exception as e:
        print(f"模型加载失败: {e}")
        return False

# 初始化模型
if not load_model('helmet_detection'):
    print("头盔检测模型加载失败，使用通用模型")
    load_model('yolov8n')


class StatsTracker:
    """统计跟踪器：记录最新帧统计与累计统计"""
    def __init__(self):
        self.latest = {
            'total_persons': 0,
            'with_helmet': 0,
            'without_helmet': 0,
            'wearing_rate': 0.0,
            'safety_alert': False
        }
        self.aggregate = {
            'total_persons': 0,
            'with_helmet': 0,
            'without_helmet': 0,
            'wearing_rate': 0.0,
            'safety_alert': False
        }
        self.total_frames = 0
        self.last_updated = None

    def update(self, latest_stats):
        self.latest = latest_stats
        self.total_frames += 1
        self.aggregate['with_helmet'] += latest_stats['with_helmet']
        self.aggregate['without_helmet'] += latest_stats['without_helmet']
        self.aggregate['total_persons'] = self.aggregate['with_helmet'] + self.aggregate['without_helmet']
        if self.aggregate['total_persons'] > 0:
            self.aggregate['wearing_rate'] = round(
                (self.aggregate['with_helmet'] / self.aggregate['total_persons']) * 100, 2
            )
        else:
            self.aggregate['wearing_rate'] = 0.0
        self.aggregate['safety_alert'] = self.aggregate['wearing_rate'] < 80.0
        self.last_updated = datetime.utcnow().isoformat()

    def get(self):
        return {
            'latest': self.latest,
            'aggregate': self.aggregate,
            'total_frames': self.total_frames,
            'last_updated': self.last_updated
        }


stats_tracker = StatsTracker()


def filter_detections(result):
    """根据选择的类别过滤检测结果"""
    if not selected_classes:  # 如果没有选择特定类别，返回所有检测
        return result
    
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return result
    
    # 过滤出选中类别的检测框
    filtered_indices = []
    for i, box in enumerate(boxes):
        class_id = int(box.cls[0])
        if class_id in selected_classes:
            filtered_indices.append(i)
    
    if filtered_indices:
        # 使用torch索引来正确过滤
        import torch
        filtered_indices = torch.tensor(filtered_indices, dtype=torch.long)
        # 创建新的boxes对象而不是直接修改
        new_boxes = boxes[filtered_indices]
        result.boxes = new_boxes
    else:
        # 如果没有匹配的检测，清空boxes
        result.boxes = None
    
    return result

def analyze_result(result):
    """对单帧检测结果进行安全状态统计"""
    total_persons = 0
    with_helmet = 0
    without_helmet = 0

    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            class_id = int(box.cls[0])
            # 根据当前模型类型进行统计
            if current_model_key == 'helmet_detection':
                if class_id in [2, 3]:  # head_with_helmet, person_with_helmet
                    with_helmet += 1
                    total_persons += 1
                elif class_id in [1, 4]:  # head, person_without_helmet
                    without_helmet += 1
                    total_persons += 1
            elif current_model_key == 'yolov8n':
                if class_id == 0:  # person类别
                    total_persons += 1

    wearing_rate = (with_helmet / total_persons * 100) if total_persons > 0 else 0.0
    latest_stats = {
        'total_persons': total_persons,
        'with_helmet': with_helmet,
        'without_helmet': without_helmet,
        'wearing_rate': round(wearing_rate, 2),
        'safety_alert': wearing_rate < 80.0,
        'model_type': current_model_key
    }
    return latest_stats


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/get_models')
def get_models():
    """获取可用模型列表"""
    models = {}
    for key, config in AVAILABLE_MODELS.items():
        models[key] = {
            'name': config['name'],
            'classes': config['classes'],
            'current': key == current_model_key
        }
    return jsonify({'success': True, 'models': models})

@app.route('/switch_model', methods=['POST'])
def switch_model():
    """切换模型"""
    global selected_classes
    data = request.get_json()
    model_key = data.get('model_key')
    
    if not model_key or model_key not in AVAILABLE_MODELS:
        return jsonify({'success': False, 'error': '无效的模型'}), 400
    
    if load_model(model_key):
        selected_classes.clear()  # 切换模型时清空类别选择
        return jsonify({
            'success': True, 
            'message': f'已切换到: {AVAILABLE_MODELS[model_key]["name"]}',
            'classes': current_classes
        })
    else:
        return jsonify({'success': False, 'error': '模型加载失败'}), 500

@app.route('/set_classes', methods=['POST'])
def set_classes():
    """设置要检测的类别"""
    global selected_classes
    data = request.get_json()
    class_ids = data.get('class_ids', [])
    
    # 验证类别ID
    valid_ids = set()
    for class_id in class_ids:
        if isinstance(class_id, int) and class_id in current_classes:
            valid_ids.add(class_id)
    
    selected_classes = valid_ids
    return jsonify({
        'success': True, 
        'selected_classes': list(selected_classes),
        'message': f'已选择 {len(selected_classes)} 个类别' if selected_classes else '显示所有类别'
    })

@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    """设置置信度阈值"""
    global confidence_threshold
    data = request.get_json()
    conf = data.get('confidence', 0.25)
    
    # 验证置信度范围
    if isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0:
        confidence_threshold = float(conf)
        return jsonify({
            'success': True,
            'confidence': confidence_threshold,
            'message': f'置信度已设置为 {confidence_threshold:.2f}'
        })
    else:
        return jsonify({
            'success': False,
            'error': '置信度必须在0.0到1.0之间'
        }), 400

@app.route('/detect_image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '没有上传文件'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': '没有选择文件'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # 进行检测
    try:
        results = current_model.predict(source=filepath, conf=confidence_threshold, verbose=False)
        result = results[0]
        # 应用类别过滤
        result = filter_detections(result)
    except Exception as e:
        return jsonify({'success': False, 'error': f'检测失败: {e}'}), 500

    # 保存标注图片
    annotated_img = result.plot()
    annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], f'annotated_{filename}')
    cv2.imwrite(annotated_path, annotated_img)

    # 分析结果并更新累计统计（可选：仅更新latest不累计）
    latest_stats = analyze_result(result)
    stats_tracker.update(latest_stats)

    return jsonify({
        'success': True,
        'original_image': f'/static/uploads/{filename}',
        'annotated_image': f'/static/uploads/annotated_{filename}',
        'analysis': latest_stats,
        'detections': int(len(result.boxes)) if result.boxes is not None else 0
    })


@app.route('/video_feed')
def video_feed():
    """MJPEG视频流：在服务器上打开视频源进行实时检测并回传标注帧"""
    source = request.args.get('source', default='0')
    try:
        # 将数字字符串转为摄像头索引
        source_val = int(source)
    except ValueError:
        # 其它字符串作为文件路径或RTSP/HTTP流
        source_val = source

    def gen_frames():
        cap = None
        try:
            cap = cv2.VideoCapture(source_val)
            
            # 设置摄像头参数
            if isinstance(source_val, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
            
            if not cap.isOpened():
                print(f"[ERROR] 无法打开视频源: {source_val}")
                # 生成错误图像
                error_frame = create_error_frame("无法访问摄像头")
                ret, buffer = cv2.imencode('.jpg', error_frame)
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                return
            
            print(f"[INFO] 成功打开视频源: {source_val}")
            frame_count = 0
            
            while True:
                try:
                    success, frame = cap.read()
                    if not success:
                        print("[WARNING] 无法读取帧")
                        break
                    
                    frame_count += 1
                    
                    # 模型推理
                    try:
                        results = current_model.predict(source=frame, conf=confidence_threshold, verbose=False)
                        result = results[0]
                        # 应用类别过滤
                        result = filter_detections(result)
                        annotated = result.plot()
                        latest_stats = analyze_result(result)
                        stats_tracker.update(latest_stats)
                    except Exception as e:
                        print(f"[ERROR] 模型推理失败: {e}")
                        annotated = frame

                    # 编码为JPEG
                    ret, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ret:
                        print("[ERROR] 图像编码失败")
                        continue
                        
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    
                    # 每100帧打印一次状态
                    if frame_count % 100 == 0:
                        print(f"[INFO] 已处理 {frame_count} 帧")
                        
                except Exception as e:
                    print(f"[ERROR] 帧处理异常: {e}")
                    break
                    
        except Exception as e:
            print(f"[ERROR] 视频流异常: {e}")
        finally:
            if cap is not None:
                cap.release()
                print("[INFO] 摄像头已释放")

    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def create_error_frame(message):
    """创建错误提示图像"""
    import numpy as np
    # 创建黑色背景
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # 添加文字
    cv2.putText(frame, message, (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, "Please check camera permissions", (50, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame


@app.route('/stats')
def stats():
    """返回最新与累计统计"""
    return jsonify({'success': True, 'stats': stats_tracker.get()})

@app.route('/get_status')
def get_status():
    """获取当前系统状态"""
    return jsonify({
        'success': True,
        'current_model': current_model_key,
        'selected_classes': list(selected_classes),
        'available_classes': current_classes,
        'confidence_threshold': confidence_threshold
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)