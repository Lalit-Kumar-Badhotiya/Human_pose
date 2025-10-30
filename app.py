
import os
import subprocess
from flask import Flask, Response, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'Dataset'
app.config['OUTPUT_FOLDER_POSE'] = 'output_pose'
app.config['OUTPUT_FOLDER_YOLO'] = 'output'

TASKS = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    if file:
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)

        action = request.form['action']
        task_id = filename + action
        is_image = filename.lower().endswith(('.png', '.jpg', '.jpeg'))

        if action == 'Run Pose':
            output_folder = app.config['OUTPUT_FOLDER_POSE']
            output_filename = f"pose_{filename}"
            if is_image:
                output_filename = f"pose_{os.path.splitext(filename)[0]}.png"

            output_path = os.path.join(output_folder, output_filename)
            
            process = subprocess.Popen(['python', '-u', 'pose.py', input_path, output_folder], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            TASKS[task_id] = {'process': process, 'output_folder': output_folder, 'output_filename': output_filename, 'is_image': is_image}
            
            return redirect(url_for('processing', task_id=task_id))

        elif action == 'Run YOLO':
            output_folder = app.config['OUTPUT_FOLDER_YOLO']
            output_filename = f"pose_{filename}"
            if is_image:
                output_filename = f"pose_{os.path.splitext(filename)[0]}.png"
            output_path = os.path.join(output_folder, output_filename)

            process = subprocess.Popen(['python', '-u', 'yolo.py', input_path, output_path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            TASKS[task_id] = {'process': process, 'output_folder': output_folder, 'output_filename': output_filename, 'is_image': is_image}
            
            return redirect(url_for('processing', task_id=task_id))

    return redirect(url_for('index'))

@app.route('/processing/<task_id>')
def processing(task_id):
    return render_template('processing.html', task_id=task_id)

import time

@app.route('/progress/<task_id>')
def progress(task_id):
    def generate():
        process = TASKS[task_id]['process']
        while process.poll() is None:
            line = process.stdout.readline()
            if line.startswith('Progress'):
                yield f"data: {line.strip()}\n\n"
        time.sleep(1) # Add a small delay
        yield f"data: Done\n\n"

    return Response(generate(), mimetype='text/event-stream')

from flask import send_file

@app.route('/results/<task_id>')
def results(task_id):
    task = TASKS.get(task_id)
    if task:
        output_path = os.path.join(task['output_folder'], task['output_filename'])
        if os.path.exists(output_path):
            file_url = url_for('serve_file', folder=task['output_folder'], filename=task['output_filename'])
            return render_template('results.html', file_url=file_url, task_id=task_id, is_image=task.get('is_image', False))
        else:
            return "Output file not found!"
    else:
        return "Task not found!"

@app.route('/files/<folder>/<filename>')
def serve_file(folder, filename):
    return send_from_directory(folder, filename)

@app.route('/cleanup/<task_id>')
def cleanup(task_id):
    TASKS.pop(task_id, None)
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
