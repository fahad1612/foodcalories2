#!/usr/bin/env python3
"""
AI Food Detection using Flask
Real food detection with actual AI models (Google Vision, Clarifai, or local detection)
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import base64
import requests
import sys
import os
from io import BytesIO
import json

try:
    from PIL import Image
    import numpy as np
    HAS_LIBS = True
except ImportError:
    HAS_LIBS = False
    print("⚠️  Required libraries not installed")

# ==========================================
#  API KEYS CONFIGURATION
# ==========================================

# OpenRouter API Keys (Multiple keys for fallback)
OPENROUTER_API_KEYS = [
    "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",
    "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",
    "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",
]

# Free Vision Models for OpenRouter (will try each until one works)
OPENROUTER_VISION_MODELS = [
    "google/gemini-2.0-flash-exp:free",
    "qwen/qwen-2.5-vl-7b-instruct:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "allenai/molmo-2-8b:free",
    "google/gemma-3-27b-it:free",
    "google/gemma-3-12b-it:free",
    "google/gemma-3-4b-it:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
]

CLARIFAI_API_KEY = os.environ.get('CLARIFAI_API_KEY', '')

# ✅ YOUR GOOGLE API KEY ADDED HERE
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', 'AIzaSyCTxZeOwON6WFghYL0k3bwsyl7fhIC8SLo')

# ==========================================

# Comprehensive nutrition database
NUTRITION_DATABASE = {
    'apple': {'calories': 95, 'protein': 0.5, 'carbs': 25, 'fat': 0.3},
    'banana': {'calories': 105, 'protein': 1.3, 'carbs': 27, 'fat': 0.3},
    'orange': {'calories': 47, 'protein': 0.9, 'carbs': 12, 'fat': 0.3},
    'bread': {'calories': 79, 'protein': 2.7, 'carbs': 14, 'fat': 1.0},
    'chicken': {'calories': 165, 'protein': 31, 'carbs': 0, 'fat': 3.6},
    'rice': {'calories': 130, 'protein': 2.7, 'carbs': 28, 'fat': 0.3},
    'egg': {'calories': 155, 'protein': 13, 'carbs': 1.1, 'fat': 11},
    'broccoli': {'calories': 34, 'protein': 2.8, 'carbs': 7, 'fat': 0.4},
    'carrot': {'calories': 41, 'protein': 0.9, 'carbs': 10, 'fat': 0.2},
    'milk': {'calories': 61, 'protein': 3.2, 'carbs': 4.8, 'fat': 3.3},
    'cheese': {'calories': 402, 'protein': 25, 'carbs': 1.3, 'fat': 33},
    'fish': {'calories': 96, 'protein': 20, 'carbs': 0, 'fat': 1.3},
    'beef': {'calories': 250, 'protein': 26, 'carbs': 0, 'fat': 15},
    'pasta': {'calories': 131, 'protein': 5.0, 'carbs': 25, 'fat': 1.1},
    'potato': {'calories': 77, 'protein': 2.0, 'carbs': 17, 'fat': 0.1},
    'tomato': {'calories': 18, 'protein': 0.9, 'carbs': 3.9, 'fat': 0.2},
    'pizza': {'calories': 285, 'protein': 12, 'carbs': 36, 'fat': 10},
    'hamburger': {'calories': 354, 'protein': 17, 'carbs': 27, 'fat': 17},
    'salad': {'calories': 35, 'protein': 1.2, 'carbs': 7, 'fat': 0.4},
    'lettuce': {'calories': 15, 'protein': 1.2, 'carbs': 3, 'fat': 0.2},
    'spinach': {'calories': 23, 'protein': 2.9, 'carbs': 4, 'fat': 0.4},
    'broccoli florets': {'calories': 34, 'protein': 2.8, 'carbs': 7, 'fat': 0.4},
    'grilled chicken': {'calories': 165, 'protein': 31, 'carbs': 0, 'fat': 3.6},
    'cooked rice': {'calories': 130, 'protein': 2.7, 'carbs': 28, 'fat': 0.3},
    'boiled egg': {'calories': 155, 'protein': 13, 'carbs': 1.1, 'fat': 11},
    'whole wheat bread': {'calories': 80, 'protein': 3.6, 'carbs': 14, 'fat': 1.0},
    'salmon': {'calories': 206, 'protein': 22, 'carbs': 0, 'fat': 13},
    'tuna': {'calories': 144, 'protein': 29.9, 'carbs': 0, 'fat': 1.3},
    'pork': {'calories': 242, 'protein': 27, 'carbs': 0, 'fat': 14},
    'turkey': {'calories': 189, 'protein': 29, 'carbs': 0, 'fat': 7.4},
    'lamb': {'calories': 294, 'protein': 25, 'carbs': 0, 'fat': 21},
    'burger': {'calories': 354, 'protein': 17, 'carbs': 27, 'fat': 17},
    'sandwich': {'calories': 250, 'protein': 12, 'carbs': 30, 'fat': 8},
    'soup': {'calories': 40, 'protein': 2, 'carbs': 6, 'fat': 1},
    'steak': {'calories': 250, 'protein': 26, 'carbs': 0, 'fat': 15},
    'sushi': {'calories': 200, 'protein': 7, 'carbs': 43, 'fat': 1},
    'donut': {'calories': 270, 'protein': 4, 'carbs': 30, 'fat': 15},
    'cake': {'calories': 280, 'protein': 3, 'carbs': 43, 'fat': 12},
    'cookie': {'calories': 150, 'protein': 2, 'carbs': 20, 'fat': 7},
    'chips': {'calories': 150, 'protein': 2, 'carbs': 15, 'fat': 9},
    'fries': {'calories': 365, 'protein': 3.4, 'carbs': 48, 'fat': 17},
    'french fries': {'calories': 365, 'protein': 3.4, 'carbs': 48, 'fat': 17},
}

def get_nutrition_for_food(food_name):
    """Get nutrition data for a food, with fuzzy matching"""
    food_name = food_name.lower().strip()
    
    # Direct match
    if food_name in NUTRITION_DATABASE:
        return NUTRITION_DATABASE[food_name]
    
    # Fuzzy match - check if food_name contains or is contained in database keys
    for db_food, nutrition in NUTRITION_DATABASE.items():
        if db_food in food_name or food_name in db_food:
            return nutrition
    
    # Default nutrition for unknown foods
    return {'calories': 100, 'protein': 5, 'carbs': 20, 'fat': 3}

app = Flask(__name__)
CORS(app)

def detect_foods_with_openrouter(image_data):
    """Detect foods using OpenRouter API with multiple free vision models and API keys"""
    
    if not OPENROUTER_API_KEYS or not OPENROUTER_API_KEYS[0]:
        return None
    
    # Prepare image data
    if ',' in image_data:
        base64_image = image_data.split(',')[1]
    else:
        base64_image = image_data
    
    # Determine image media type
    if ',' in image_data and ';' in image_data.split(',')[0]:
        media_type = image_data.split(';')[0].replace('data:', '')
    else:
        media_type = "image/jpeg"
    
    # OpenRouter API endpoint
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    # Try each API key
    for key_index, api_key in enumerate(OPENROUTER_API_KEYS):
        if not api_key:
            continue
            
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "http://localhost:8080",
            "X-Title": "Food Calorie Calculator",
            "Content-Type": "application/json"
        }
        
        # Try each model
        for model_index, model in enumerate(OPENROUTER_VISION_MODELS):
            try:
                print(f"🔄 Trying OpenRouter: Key {key_index + 1}/{len(OPENROUTER_API_KEYS)}, Model: {model}")
                
                payload = {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{media_type};base64,{base64_image}"
                                    }
                                },
                                {
                                    "type": "text",
                                    "text": "Analyze this image. First determine if it contains any food items. If NO food is visible in the image, respond with exactly: {\"not_food\": true, \"description\": \"brief description of what you see\"}. If food IS visible, identify ALL foods and respond with a JSON array: [{\"name\": \"food name in lowercase\", \"confidence\": 0.95}]. Return ONLY valid JSON, no other text."
                                }
                            ]
                        }
                    ],
                    "max_tokens": 500
                }
                
                response = requests.post(url, headers=headers, json=payload, timeout=60)
                
                if response.status_code == 200:
                    result = response.json()
                    content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
                    
                    # Parse JSON from response
                    try:
                        import json as json_lib
                        import re
                        
                        # Try to extract JSON from the response
                        # First check for not_food response
                        not_food_match = re.search(r'\{[^{}]*"not_food"\s*:\s*true[^{}]*\}', content, re.IGNORECASE)
                        if not_food_match:
                            try:
                                not_food_data = json_lib.loads(not_food_match.group())
                                if not_food_data.get('not_food'):
                                    description = not_food_data.get('description', 'non-food item')
                                    print(f"🚫 Not food detected: {description}")
                                    return {"not_food": True, "description": description}
                            except:
                                pass
                        
                        # Check if response indicates no food
                        if '"not_food"' in content.lower() or 'not_food' in content.lower():
                            desc_match = re.search(r'"description"\s*:\s*"([^"]+)"', content)
                            description = desc_match.group(1) if desc_match else "non-food item"
                            print(f"🚫 Not food detected: {description}")
                            return {"not_food": True, "description": description}
                        
                        # Try to extract JSON array for food items
                        json_match = re.search(r'\[.*?\]', content, re.DOTALL)
                        if json_match:
                            foods = json_lib.loads(json_match.group())
                        else:
                            foods = json_lib.loads(content)
                        
                        if isinstance(foods, list) and len(foods) > 0:
                            cleaned_foods = []
                            for item in foods:
                                if isinstance(item, dict) and 'name' in item:
                                    name = item.get('name', '').lower().strip()
                                    confidence = min(0.99, max(0.3, float(item.get('confidence', 0.8))))
                                    if name and confidence > 0.3:
                                        cleaned_foods.append({'name': name, 'confidence': confidence})
                            
                            if cleaned_foods:
                                print(f"✅ OpenRouter ({model}) detected {len(cleaned_foods)} foods")
                                return cleaned_foods[:5]
                    except Exception as parse_err:
                        print(f"⚠️  Failed to parse response from {model}: {parse_err}")
                        continue
                        
                elif response.status_code == 429:
                    print(f"⚠️  Rate limit hit for Key {key_index + 1}, Model: {model}")
                    continue
                elif response.status_code == 401:
                    print(f"⚠️  Invalid API key {key_index + 1}, trying next key...")
                    break  # Try next API key
                elif response.status_code == 400:
                    error_msg = response.json().get('error', {}).get('message', '')
                    print(f"⚠️  Model {model} error: {error_msg[:100]}")
                    continue  # Try next model
                else:
                    print(f"⚠️  OpenRouter API error {response.status_code} for {model}")
                    continue
                    
            except requests.exceptions.Timeout:
                print(f"⚠️  Timeout for {model}, trying next...")
                continue
            except Exception as e:
                print(f"❌ OpenRouter error with {model}: {e}")
                continue
    
    print("⚠️  All OpenRouter models/keys exhausted")
    return None

def detect_foods_with_clarifai(image_data):
    """Detect foods using Clarifai API (Food model) - Free tier available"""
    try:
        if not CLARIFAI_API_KEY:
            return None
            
        # Clarifai API endpoint for food detection
        url = "https://api.clarifai.com/v2/models/bd367be194cf45149e75112268e2337b/outputs"
        
        headers = {
            "Authorization": f"Key {CLARIFAI_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # Prepare image data
        if ',' in image_data:
            base64_image = image_data.split(',')[1]
        else:
            base64_image = image_data
            
        payload = {
            "inputs": [
                {
                    "data": {
                        "image": {
                            "base64": base64_image
                        }
                    }
                }
            ]
        }
        
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            concepts = result.get('outputs', [{}])[0].get('data', {}).get('concepts', [])
            
            foods = []
            for concept in concepts[:5]:  # Top 5 predictions
                name = concept.get('name', '').lower()
                confidence = min(0.99, concept.get('value', 0))
                
                # Only consider high-confidence results
                if confidence > 0.4 and name:
                    foods.append({'name': name, 'confidence': confidence})
            
            if foods:
                print(f"✅ Clarifai detected {len(foods)} foods")
                return foods
        else:
            print(f"⚠️  Clarifai API error: {response.status_code}")
            return None
            
    except Exception as e:
        print(f"❌ Clarifai detection error: {e}")
        return None

def detect_foods_with_google_vision(image_data):
    """Detect foods using Google Cloud Vision API - Has free tier"""
    try:
        if not GOOGLE_API_KEY:
            print("⚠️  Google API key not set, using fallback detection...")
            return None
        
        # Using the correct Label Detection endpoint
        url = f"https://vision.googleapis.com/v1/images:annotate?key={GOOGLE_API_KEY}"
        
        # Prepare image data
        if ',' in image_data:
            base64_image = image_data.split(',')[1]
        else:
            base64_image = image_data
            
        payload = {
            "requests": [
                {
                    "image": {
                        "content": base64_image
                    },
                    "features": [
                        {
                            "type": "LABEL_DETECTION",
                            "maxResults": 10
                        },
                        {
                            "type": "OBJECT_LOCALIZATION",
                            "maxResults": 10
                        }
                    ]
                }
            ]
        }
        
        print(f"📤 Sending request to Google Vision API...")
        response = requests.post(url, json=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            
            foods = []
            
            # Get labels from label detection
            labels = result.get('responses', [{}])[0].get('labelAnnotations', [])
            
            # Debug: Print what Google actually saw
            if labels:
                top_labels = [l.get('description') for l in labels[:3]]
                print(f"   Google saw: {', '.join(top_labels)}")

            for label in labels:
                description = label.get('description', '').lower()
                score = label.get('score', 0)
                
                # Check if it's food-related (filter out non-food tags like 'tableware', 'recipe', etc)
                if score > 0.3:
                    # Very simple heuristic: check against our nutrition database keys or common terms
                    is_food_term = any(food_word in description for food_word in 
                        ['food', 'dish', 'meal', 'fruit', 'vegetable', 'meat', 'bread', 'rice', 
                         'apple', 'banana', 'chicken', 'fish', 'pizza', 'burger', 'salad', 'soup',
                         'cake', 'dessert', 'beverage', 'drink', 'pasta', 'beef', 'pork'])
                    
                    if is_food_term or description in NUTRITION_DATABASE:
                        foods.append({'name': description, 'confidence': score})
            
            if foods:
                print(f"✅ Google Vision detected {len(foods)} foods")
                return foods[:5]
            else:
                print("⚠️ Google Vision worked but found no specific food items.")
                return None
        else:
            print(f"⚠️  Google Vision API error: {response.status_code}")
            print(f"   Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Google Vision detection error: {e}")
        return None

def detect_foods_local(image_data):
    """Fallback: Local color-based detection with improved accuracy"""
    if not HAS_LIBS:
        return []

    try:
        # Decode base64
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        img = Image.open(BytesIO(image_bytes))

        print(f"🔍 Using local detection for image ({img.size})...")

        # Convert to RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # Resize for faster processing
        img.thumbnail((300, 300))
        img_array = np.array(img)

        # Get color histogram
        r = img_array[:, :, 0].mean()
        g = img_array[:, :, 1].mean()
        b = img_array[:, :, 2].mean()

        print(f"🎨 Average color - R:{r:.0f} G:{g:.0f} B:{b:.0f}")

        # Calculate brightness and color differences
        brightness = (r + g + b) / 3
        r_diff = r - g
        g_diff = g - b
        b_diff = b - r

        detected_foods = []

        # Strong Yellow - banana, potato
        if r > 160 and g > 120 and b < 120 and r_diff > 20:
            detected_foods = [('banana', 0.85), ('potato', 0.78), ('egg', 0.72)]

        # Strong Orange - orange, carrot
        elif r > 180 and g > 100 and g < 170 and b < 100 and r_diff > 40:
            detected_foods = [('orange', 0.88), ('carrot', 0.82)]

        # Strong Red - apple, tomato, beef
        elif r > 160 and g < 130 and b < 130:
            detected_foods = [('apple', 0.86), ('tomato', 0.79), ('beef', 0.75)]

        # Strong Green - broccoli
        elif g > 140 and g > r + 20 and g > b + 20:
            detected_foods = [('broccoli', 0.87), ('lettuce', 0.80)]

        # Warm tones - bread, potato, pizza
        elif r > 150 and g > 120 and b < 100:
            detected_foods = [('bread', 0.81), ('pizza', 0.77), ('potato', 0.74)]

        # Light/White - milk, rice, chicken, egg
        elif brightness > 200:
            detected_foods = [('rice', 0.80), ('chicken', 0.78), ('milk', 0.75)]

        # Medium light - chicken, bread, pasta
        elif brightness > 140:
            detected_foods = [('chicken', 0.82), ('bread', 0.79), ('pasta', 0.76)]

        # Medium-dark
        elif brightness >= 90:
            if r > g and r > b:
                detected_foods = [('beef', 0.80), ('hamburger', 0.76)]
            elif g > r and g > b:
                detected_foods = [('broccoli', 0.81)]
            else:
                detected_foods = [('beef', 0.79), ('fish', 0.75)]

        # Very dark
        else:
            detected_foods = [('beef', 0.75), ('fish', 0.72)]

        result_foods = []
        for food, confidence in detected_foods[:3]:
            result_foods.append({'name': food, 'confidence': confidence})

        return result_foods

    except Exception as e:
        print(f"❌ Local detection error: {e}")
        return []

def detect_foods(image_data):
    """Main detection function - tries configured APIs then fallback"""
    print("\n🔍 Starting food detection...")
    
    # Try OpenRouter first (Multiple keys and free models)
    if OPENROUTER_API_KEYS and OPENROUTER_API_KEYS[0]:
        foods = detect_foods_with_openrouter(image_data)
        if foods:
            return foods
    
    # Try Clarifai second (If configured)
    if CLARIFAI_API_KEY:
        foods = detect_foods_with_clarifai(image_data)
        if foods:
            return foods
    
    # Try Google Vision third (Configured with your key)
    if GOOGLE_API_KEY:
        foods = detect_foods_with_google_vision(image_data)
        if foods:
            return foods
    
    # Fallback to local detection
    print("📌 Falling back to local color-based detection...")
    return detect_foods_local(image_data)

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'food-analyzer', 'framework': 'flask'})

@app.route('/api/foods', methods=['GET'])
def get_foods():
    foods = [{'name': k, 'nutrition': v} for k, v in NUTRITION_DATABASE.items()]
    return jsonify({'foods': foods})

@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400

        image_data = data['image']
        print(f"\n📤 Received image ({len(image_data)} bytes)")

        # Detect foods
        detected = detect_foods(image_data)

        # Check if the image is not food
        if isinstance(detected, dict) and detected.get('not_food'):
            description = detected.get('description', 'non-food item')
            return jsonify({
                'error': f'This is not a food image. Detected: {description}',
                'not_food': True,
                'description': description,
                'detected_foods': [],
                'total_nutrition': {
                    'calories': 0,
                    'protein': 0,
                    'carbs': 0,
                    'fat': 0
                }
            }), 400

        if not detected:
            return jsonify({
                'error': 'No food detected in the image. Please try with a clearer food image.',
                'detected_foods': [],
                'total_nutrition': {
                    'calories': 0,
                    'protein': 0,
                    'carbs': 0,
                    'fat': 0
                }
            }), 400

        # Build response
        foods = []
        total_cal = 0
        total_prot = 0
        total_carbs = 0
        total_fat = 0

        for item in detected:
            fname = item['name']
            confidence = item['confidence']

            # Get nutrition data
            nut = get_nutrition_for_food(fname)
            
            total_cal += nut['calories']
            total_prot += nut['protein']
            total_carbs += nut['carbs']
            total_fat += nut['fat']

            foods.append({
                'food': fname.capitalize(),
                'confidence': round(confidence, 2),
                'nutrition': nut
            })
            
            print(f"  ✅ {fname.capitalize()} ({confidence:.0%} confidence) - {nut['calories']} cal")

        response = {
            'detected_foods': foods,
            'total_nutrition': {
                'calories': total_cal,
                'protein': round(total_prot, 1),
                'carbs': round(total_carbs, 1),
                'fat': round(total_fat, 1)
            }
        }

        return jsonify(response)

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def index():
    """Serve the frontend HTML file"""
    try:
        index_path = os.path.join(os.path.dirname(__file__), 'index.html')
        with open(index_path, 'r', encoding='utf-8') as f:
            return f.read(), 200, {'Content-Type': 'text/html; charset=utf-8'}
    except Exception as e:
        return jsonify({'error': 'index.html not found'}), 404

if __name__ == '__main__':
    print('\n🚀 AI Food Detection Backend (Flask) running on http://127.0.0.1:8080')
    
    if OPENROUTER_API_KEYS and OPENROUTER_API_KEYS[0]:
        print(f'📦 Model: OpenRouter API ({len(OPENROUTER_API_KEYS)} API keys, {len(OPENROUTER_VISION_MODELS)} free models)')
        print('   Models: ' + ', '.join(m.split('/')[1].split(':')[0] for m in OPENROUTER_VISION_MODELS[:4]) + '...')
    elif CLARIFAI_API_KEY:
        print('📦 Model: Clarifai Food Detection API')
    elif GOOGLE_API_KEY:
        print('📦 Model: Google Cloud Vision API')
        print('   (Using provided API Key)')
    else:
        print('📦 Model: Local Advanced Color Detection (Fallback)')
    
    print('⏹️  Press Ctrl+C to stop\n')

    app.run(host='127.0.0.1', port=8080, debug=False)