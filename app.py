from flask import Flask, request, render_template, send_from_directory
import os
from melanoma_detection import predict_melanoma
from evaluation.evaluate_model import load_metrics

app = Flask(__name__)

# Define directories
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Maximum file size (e.g., 16MB)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Allowed file extensions
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    # Load model metrics
    try:
        train_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'train')
        test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'test')
        metrics = load_metrics(train_dir, test_dir, benign_folder='benign', malignant_folder='malignant')
    except Exception as e:
        metrics = {
            'binary_accuracy': 0,
            'binary_f1': 0,
            'binary_recall': 0,
            'binary_auc': 0
        }
        print(f"Error loading metrics: {e}")

    if request.method == 'POST':
        # Check if a file was uploaded
        if 'file' not in request.files:
            return render_template('upload.html', error='No file part', metrics=metrics)
        
        file = request.files['file']
        
        # Check if a file was selected
        if file.filename == '':
            return render_template('upload.html', error='No file selected', metrics=metrics)
        
        if file and allowed_file(file.filename):
            # Save the uploaded file
            filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filename)
            
            try:
                # Predict using the melanoma detection model
                features, binary_result, subtype_result = predict_melanoma(filename)
                
                # Prepare results for display
                result = {
                    'binary': binary_result,
                    'subtype': subtype_result if subtype_result else 'N/A',
                    'features': {
                        'contrast': round(features[0], 2),
                        'homogeneity': round(features[1], 2),
                        'energy': round(features[2], 2),
                        'correlation': round(features[3], 2)
                    },
                    'image_path': os.path.join('uploads', file.filename)
                }
                
                return render_template('upload.html', result=result, metrics=metrics)
            
            except Exception as e:
                return render_template('upload.html', error=f"Error processing image: {str(e)}", metrics=metrics)
        
        else:
            return render_template('upload.html', error='Invalid file format. Please upload a JPG, JPEG, or PNG file.', metrics=metrics)
    
    # GET request: Show the upload form
    return render_template('upload.html', metrics=metrics)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)