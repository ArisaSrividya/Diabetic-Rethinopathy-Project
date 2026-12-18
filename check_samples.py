import os, cv2, numpy as np, tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input

IMG_SIZE = 256
NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

def crop_black_border(img, tol=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if mask.sum() < 1000:
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max()+1, xs.min():xs.max()+1]

def make_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=img.dtype)
    out[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = img
    return out

def preprocess_image(img, size=IMG_SIZE):
    img = crop_black_border(img)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, int(round(w*scale))), max(1, int(round(h*scale)))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(img, (0, 0), size / 30)
    img = cv2.addWeighted(img, 4, blur, -4, 128)
    img = make_square(img)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size//2, size//2), int(size*0.48), 255, -1)
    return cv2.bitwise_and(img, img, mask=mask)

model = tf.keras.models.load_model("best_final.keras")
print(f"{'File':45} {'True':>6} {'Pred':>6}  Confidence")
for f in sorted(os.listdir("samples")):
    img = preprocess_image(cv2.imread(os.path.join("samples", f)))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32")
    p = model.predict(preprocess_input(rgb)[None], verbose=0)[0]
    true = int(f.split("_")[0].replace("grade", ""))
    print(f"{f:45} {true:>6} {p.argmax():>6}  {p.max():.0%}")