import os
import datetime
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
import tensorflow_datasets as tfds
from keras import layers, models, backend
from keras.utils import to_categorical

EN_labels = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "a", "b", "d", "e",
    "f", "g", "h", "n", "q", "r", "t"
]

CMNIST = [
    "А", "Ә", "Б", "В", "Г", "Ғ", "Д", "Е", "Ё", "Ж", "З", "И", "Й", "К",
    "Қ", "Л", "М", "Н", "Ң", "О", "Ө", "П", "Р", "С", "Т", "У", "Ұ", "Ү",
    "Ф", "Х", "Һ", "Ц", "Ч", "Ш", "Щ", "Ъ", "Ы", "І", "Ь", "Э", "Ю", "Я"
]

BG_labels = [
    "А", "Б", "В", "Г", "Д", "Е", "Ж", "З", "И", "Й", "К", "Л", "М", "Н", "О",
    "П", "Р", "С", "Т", "У", "Ф", "Х", "Ц", "Ч", "Ш", "Щ", "Ъ", "Ь", "Ю", "Я"
]

BG_EN = [
    "A", "B", "V", "G", "D", "E", "Zh", "Z", "I", "Y", "K", "L", "M", "N", "O", "P",
    "R", "S", "T", "U", "F", "H", "Ts", "Ch", "Sh", "Sht", "Hard", "Soft", "Yu", "Ya"
]

drawing = False
xi, yi = -1, -1
mode = "EN"
result_text = "Press [E] for EN, [B] for BG, [C] to clear"

def prepare(img):

    ys, xs = np.where(img > 40)
    if len(ys) == 0:
        return np.zeros((28, 28), dtype=np.uint8)
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape
    scale = 20 / max(h, w)
    img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), dtype=np.uint8)
    y0 = (28 - img.shape[0]) // 2
    x0 = (28 - img.shape[1]) // 2
    out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return out

def cnn(num_classes):

    model = models.Sequential([
        layers.Input((28, 28, 1)),
        layers.Rescaling(1. / 255),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.summary()

    model.compile(
        optimizer='rmsprop',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def train(name, x_train, y_train, x_test, y_test, num_classes, epochs, batch_size):
    x_train = x_train.reshape((-1, 28, 28, 1)).astype("float32")
    x_test = x_test.reshape((-1, 28, 28, 1)).astype("float32")
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)

    model = cnn(num_classes)
    logdir = os.path.join("logs", f"{name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}")
    callbacks = []
    if backend.backend() == "tensorflow":
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=logdir, histogram_freq=1))

    model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        validation_freq=1,
        callbacks=callbacks
    )

    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"[{name}] Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")
    return model, test_acc

def load_emnist():
    ds_train, ds_test = tfds.load('emnist/balanced', split=['train', 'test'], as_supervised=True)

    def to_numpy(ds):
        images, labels = next(iter(tfds.as_numpy(ds.batch(200000))))
        return np.transpose(images, (0, 2, 1, 3)), labels

    x_tr, y_tr = to_numpy(ds_train)
    x_te, y_te = to_numpy(ds_test)
    return x_tr, y_tr, x_te, y_te

def load_cmnist(path="cmnist", col="balanced42"):

    img_map = {}
    for root, _, files in os.walk(os.path.join(path, "allbi")):
        for f in files:
            if f.lower().endswith(".png"):
                img_map[f] = os.path.join(root, f)

    def load_split(csv_file):
        df = pd.read_csv(os.path.join(path, csv_file))
        df = df[df[col].notna() & (df[col] != -1)]
        xs, ys = [], []
        for _, r in df.iterrows():
            p = img_map.get(os.path.basename(str(r["filename"])))
            if p is None:
                continue
            letter = CMNIST[int(float(r[col]))]
            if letter not in BG_labels:
                continue
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            xs.append(prepare(255 - img))
            ys.append(BG_labels.index(letter))
        return np.array(xs), np.array(ys)

    x_tr, y_tr = load_split("train.csv")
    te_csv = "test.csv" if os.path.exists(os.path.join(path, "test.csv")) else "validation.csv"
    x_te, y_te = load_split(te_csv)

    p = np.random.permutation(len(x_tr))
    return x_tr[p], y_tr[p], x_te, y_te

def draw_and_predict(en_model, bg_model):
    global drawing, xi, yi, mode, result_text
    canvas = np.zeros((360, 360), dtype=np.uint8)

    def predict_canvas():
        global result_text
        if canvas.max() == 0:
            return
        small = prepare(canvas).reshape((1, 28, 28, 1)).astype("float32")
        if mode == "EN":
            pred = en_model.predict(small, verbose=0)[0]
            idx = int(np.argmax(pred))
            print(f"[EN] {EN_labels[idx]} ({pred[idx] * 100:.1f}%)")
            # result_text = f"{EN_labels[idx]} ({pred[idx] * 100:.1f}%)"
        else:
            pred = bg_model.predict(small, verbose=0)[0]
            idx = int(np.argmax(pred))
            print(f"[BG] {BG_labels[idx]} ({pred[idx] * 100:.1f}%)")
            # result_text = f"{BG_EN[idx]} ({pred[idx] * 100:.1f}%)"

    def interactive_drawing(event, x, y, flags, param):
        global drawing, xi, yi
        if event == cv2.EVENT_LBUTTONDOWN and y < 310:
            drawing = True
            xi, yi = x, y
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            if y < 310:
                cv2.line(canvas, (xi, yi), (x, y), 255, 16)
                predict_canvas()
            xi, yi = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            predict_canvas()

    cv2.namedWindow("Draw Letter")
    cv2.setMouseCallback("Draw Letter", interactive_drawing)

    while True:
        view = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        cv2.line(view, (0, 310), (360, 310), (100, 100, 100), 1)
        cv2.putText(view, f"[{mode}] {result_text}", (10, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 0), 1)
        cv2.imshow("Draw Letter", view)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("e"), ord("E")):
            mode = "EN"
            predict_canvas()
        elif key in (ord("b"), ord("B")):
            mode = "BG"
            predict_canvas()
        elif key in (ord("c"), ord("C"), ord("x"), ord("X")):
            canvas[:, :] = 0
            result_text = "Cleared"
        elif key in (27, ord("q"), ord("Q")):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    if backend.backend() == "torch":
        import torch
    print(backend.backend())

    en_x_tr, en_y_tr, en_x_te, en_y_te = load_emnist()
    en_model, en_acc = train("emnist", en_x_tr, en_y_tr, en_x_te, en_y_te, len(EN_labels), epochs=10, batch_size=128)

    bg_x_tr, bg_y_tr, bg_x_te, bg_y_te = load_cmnist("cmnist", "balanced42")
    bg_model, bg_acc = train("cmnist", bg_x_tr, bg_y_tr, bg_x_te, bg_y_te, len(BG_labels), epochs=10, batch_size=64)

    print(f"EN acc: {en_acc:.4f} | BG acc: {bg_acc:.4f}")
    draw_and_predict(en_model, bg_model)
