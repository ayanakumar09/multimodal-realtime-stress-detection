from flask import Flask, request, jsonify
import numpy as np
from final import analyze_inputs

app = Flask(__name__)

@app.route('/hr', methods=['POST'])
def receive_hr():
    data = request.get_json()

    bpm = data.get("bpm", 0)
    print("❤️ Received BPM:", bpm)

    hrv_array = np.array([bpm])

    result = analyze_inputs(hrv_array=hrv_array)

    print("🧠 Result:", result)

    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
