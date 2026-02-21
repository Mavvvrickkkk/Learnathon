import math
from flask import Flask, request, jsonify
from fraud_engine import detect_fraud

app = Flask(__name__)

REQUIRED_FIELDS = ["user_id", "amount", "hour", "lat", "lon", "device"]


@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json(force=True, silent=True)

    # Input validation
    if not data:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        user_id = int(data["user_id"])
        amount  = float(data["amount"])
        hour    = float(data["hour"])
        lat     = float(data["lat"])
        lon     = float(data["lon"])
        device  = float(data["device"])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid field types: {str(e)}"}), 400

    # Engineer derived features — must match feature_engineering.py exactly
    is_night   = 1.0 if int(hour) <= 5 else 0.0
    log_amount = math.log1p(amount)
    geo_dist   = math.sqrt((lat - 20.5) ** 2 + (lon - 78.9) ** 2)

    transaction = [amount, hour, lat, lon, device, is_night, log_amount, geo_dist]

    # Fraud detection
    try:
        result, score, reasons = detect_fraud(user_id, transaction)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Detection failed: {str(e)}"}), 500

    # 3-tier action recommendation
    if result == "FRAUD":
        action = "BLOCK transaction and alert customer immediately"
    elif result == "REVIEW":
        action = "Request step-up authentication (OTP / biometric)"
    else:
        action = "APPROVE transaction"

    return jsonify({
        "result":       result,
        "risk_score":   score,
        "risk_percent": f"{score * 100:.1f}%",
        "action":       action,
        "reasons":      reasons,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Fraud Detection API"})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)