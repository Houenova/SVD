import numpy as np
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, TextBox, Button
import tkinter as tk
from tkinter import filedialog

# --- Cấu trúc dữ liệu toàn cục để lưu trữ kết quả SVD ---
data = {
    'img': None, 'm': 0, 'n': 0,
    'UR': None, 'SR': None, 'VtR': None,
    'UG': None, 'SG': None, 'VtG': None,
    'UB': None, 'SB': None, 'VtB': None
}

def compute_svd(image_path):
    """Đọc ảnh và tính toán sẵn SVD cho cả 3 kênh [cite: 346, 354]"""
    print(f"Đang xử lý: {image_path}...")
    img = mpimg.imread(image_path).astype(np.float64)
    # Đảm bảo ảnh luôn ở thang 0-255 (một số file PNG có thể ở 0-1)
    if img.max() <= 1.0: img *= 255
    
    data['img'] = img
    data['m'], data['n'] = img.shape[0], img.shape[1]
    
    # Tách kênh màu [cite: 351, 352]
    R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]
    
    # Tính SVD một lần duy nhất 
    data['UR'], data['SR'], data['VtR'] = np.linalg.svd(R, full_matrices=False)
    data['UG'], data['SG'], data['VtG'] = np.linalg.svd(G, full_matrices=False)
    data['UB'], data['SB'], data['VtB'] = np.linalg.svd(B, full_matrices=False)
    return img

def reconstruct(k_val):
    """Tái tạo ảnh từ k thành phần chính [cite: 632, 633]"""
    R_k = data['UR'][:, :k_val] @ np.diag(data['SR'][:k_val]) @ data['VtR'][:k_val, :]
    G_k = data['UG'][:, :k_val] @ np.diag(data['SG'][:k_val]) @ data['VtG'][:k_val, :]
    B_k = data['UB'][:, :k_val] @ np.diag(data['SB'][:k_val]) @ data['VtB'][:k_val, :]
    
    res = np.dstack((R_k, G_k, B_k))
    res = np.clip(res, 0, 255).astype(np.uint8)
    
    # Tính sai số Frobenius và tỉ lệ nén [cite: 637, 640]
    err = np.sqrt(np.sum(data['SR'][k_val:]**2) + np.sum(data['SG'][k_val:]**2) + np.sum(data['SB'][k_val:]**2))
    ratio = (3 * k_val * (data['m'] + data['n'] + 1)) / (data['m'] * data['n'] * 3) * 100
    return res, err, ratio

# --- Thiết lập giao diện ---
fig, (ax_orig, ax_comp) = plt.subplots(1, 2, figsize=(13, 7))
plt.subplots_adjust(bottom=0.3)

img_disp = ax_comp.imshow(np.zeros((10,10,3))) # Khởi tạo khung trống
orig_disp = ax_orig.imshow(np.zeros((10,10,3)))
ax_orig.axis('off'); ax_comp.axis('off')

# Thanh trượt và Ô nhập số
ax_slid = plt.axes([0.15, 0.15, 0.4, 0.03])
k_slider = Slider(ax_slid, 'Giá trị k ', 1, 100, valinit=10, valstep=1)

ax_txt = plt.axes([0.65, 0.14, 0.08, 0.05])
text_box = TextBox(ax_txt, 'Nhập k: ', initial="10")

# Nút chọn file
ax_btn = plt.axes([0.8, 0.14, 0.1, 0.05])
btn_select = Button(ax_btn, 'Chọn Ảnh', color='#e1e1e1', hovercolor='#ffd700')

def update_ui(k_val):
    k_val = int(k_val)
    comp, err, ratio = reconstruct(k_val)
    img_disp.set_data(comp)
    ax_comp.set_title(f"Ảnh Nén (k={k_val})\nSai số: {err:.0f} | Dung lượng: {ratio:.2f}%")
    fig.canvas.draw_idle()

def on_select(event):
    root = tk.Tk(); root.withdraw() # Ẩn cửa sổ chính của tkinter
    f_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
    root.destroy()
    
    if f_path:
        new_img = compute_svd(f_path)
        orig_disp.set_data(new_img.astype(np.uint8))
        ax_orig.set_title("Ảnh Gốc")
        
        # Cập nhật giới hạn thanh trượt theo ảnh mới
        k_slider.valmax = min(data['m'], data['n'])
        k_slider.set_val(min(50, k_slider.valmax))
        update_ui(k_slider.val)

# Gán sự kiện
k_slider.on_changed(lambda v: update_ui(v))
text_box.on_submit(lambda t: k_slider.set_val(int(t)) if t.isdigit() else None)
btn_select.on_clicked(on_select)

print("Hãy nhấn nút 'Chọn Ảnh' trên giao diện để bắt đầu.")
plt.show()