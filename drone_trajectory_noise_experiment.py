import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os

# 设置中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = "output"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def generate_drone_trajectory_image(size=256, line_width=3):
    """
    生成无人机轨迹图像
    
    参数:
        size: 图像尺寸，默认256×256
        line_width: 轨迹线宽，默认3像素
        
    返回:
        np.uint8类型的灰度图像
        
    说明:
        主轨迹为对角线，模拟无人机基本飞行路径
        辅助轨迹为正弦扰动曲线，模拟风力或姿态抖动
        这种轨迹结构便于后续分析Kalman滤波对噪声的鲁棒性
    """
    # 创建全黑背景图像
    image = np.zeros((size, size), dtype=np.uint8)
    
    # 绘制主对角线轨迹（像素值255）
    for i in range(size):
        # 主对角线
        j = i
        # 绘制线宽范围内的像素
        for di in range(-line_width//2, line_width//2 + 1):
            for dj in range(-line_width//2, line_width//2 + 1):
                ni, nj = i + di, j + dj
                if 0 <= ni < size and 0 <= nj < size:
                    image[ni, nj] = 255
    
    # 绘制正弦扰动辅助轨迹（像素值200）
    for i in range(size):
        # 正弦扰动：幅度±20像素
        amplitude = 20
        j = i + int(amplitude * np.sin(2 * np.pi * i / 64))
        # 绘制线宽范围内的像素
        for di in range(-line_width//2, line_width//2 + 1):
            for dj in range(-line_width//2, line_width//2 + 1):
                ni, nj = i + di, j + dj
                if 0 <= ni < size and 0 <= nj < size:
                    image[ni, nj] = 200
    
    return image

def add_gaussian_noise(image, mean=0, std=25):
    """
    添加高斯噪声
    
    参数:
        image: 原始图像
        mean: 噪声均值，默认0
        std: 噪声标准差，默认25
        
    返回:
        添加高斯噪声后的图像
        
    说明:
        高斯噪声会增大Kalman滤波观测噪声协方差R，导致状态估计不确定性上升
        在运动状态估计中，需要合理设置R矩阵来平衡观测噪声的影响
    """
    # 生成高斯噪声
    noise = np.random.normal(mean, std, image.shape)
    # 叠加噪声并限制到[0, 255]范围
    noisy_image = image.astype(np.float32) + noise
    noisy_image = np.clip(noisy_image, 0, 255)
    
    return noisy_image.astype(np.uint8)

def add_salt_pepper_noise(image, density=0.05):
    """
    添加椒盐噪声
    
    参数:
        image: 原始图像
        density: 噪声密度，默认5%
        
    返回:
        添加椒盐噪声后的图像
        
    说明:
        椒盐噪声易造成特征点丢失，引发TSA（中断关联）失败
        在轨迹跟踪中，这种噪声可能导致关键帧匹配失败，影响运动状态估计精度
    """
    noisy_image = image.copy()
    # 计算需要添加噪声的像素数量
    num_noise_pixels = int(density * image.size)
    
    # 随机选择像素位置
    salt_coords = np.random.randint(0, image.shape[0], num_noise_pixels//2)
    pepper_coords = np.random.randint(0, image.shape[1], num_noise_pixels//2)
    
    # 添加盐噪声（白色，像素值255）
    for i in range(len(salt_coords)):
        if i < image.shape[0] and salt_coords[i] < image.shape[1]:
            noisy_image[salt_coords[i], salt_coords[i]] = 255
    
    # 添加椒噪声（黑色，像素值0）
    for i in range(len(pepper_coords)):
        if i < image.shape[0] and pepper_coords[i] < image.shape[1]:
            noisy_image[pepper_coords[i], pepper_coords[i]] = 0
    
    return noisy_image

def calculate_psnr(original, noisy):
    """
    计算峰值信噪比（PSNR）
    
    参数:
        original: 原始图像
        noisy: 噪声图像
        
    返回:
        PSNR值（dB），保留两位小数
        
    说明:
        PSNR是评估图像质量的常用指标
        在运动状态估计中，PSNR可以量化噪声对视觉观测质量的影响
    """
    # 计算均方误差（MSE）
    mse = np.mean((original.astype(np.float32) - noisy.astype(np.float32)) ** 2)
    
    # 处理MSE=0的情况
    if mse == 0:
        return float('inf')
    
    # 计算PSNR
    psnr = 10 * np.log10(255**2 / mse)
    
    return round(psnr, 2)

def main():
    """
    主程序：执行完整的噪声添加实验
    
    说明:
        该实验模拟无人机视觉传感器在不同噪声干扰下的表现
        为后续运动状态估计算法（如Kalman滤波）提供噪声特性分析
    """
    # 生成原始无人机轨迹图像
    original_image = generate_drone_trajectory_image(size=256, line_width=3)
    
    # 添加高斯噪声（标准差σ=25）
    gaussian_noisy_image = add_gaussian_noise(original_image, mean=0, std=25)
    
    # 添加椒盐噪声（密度=5%）
    salt_pepper_noisy_image = add_salt_pepper_noise(original_image, density=0.05)
    
    # 计算PSNR值
    psnr_gaussian = calculate_psnr(original_image, gaussian_noisy_image)
    psnr_salt_pepper = calculate_psnr(original_image, salt_pepper_noisy_image)
    
    # 打印PSNR结果
    print(f"高斯噪声图像PSNR: {psnr_gaussian} dB")
    print(f"椒盐噪声图像PSNR: {psnr_salt_pepper} dB")
    
    # 创建可视化图像
    plt.figure(figsize=(15, 5))
    
    # 子图1：原始图像
    plt.subplot(1, 3, 1)
    plt.imshow(original_image, cmap='gray', vmin=0, vmax=255)
    plt.title('原始图像\n(无人机轨迹)')
    plt.axis('off')
    
    # 子图2：高斯噪声图像
    plt.subplot(1, 3, 2)
    plt.imshow(gaussian_noisy_image, cmap='gray', vmin=0, vmax=255)
    plt.title(f'高斯噪声 (σ=25)\nPSNR: {psnr_gaussian} dB')
    plt.axis('off')
    
    # 子图3：椒盐噪声图像
    plt.subplot(1, 3, 3)
    plt.imshow(salt_pepper_noisy_image, cmap='gray', vmin=0, vmax=255)
    plt.title(f'椒盐噪声 (密度=5%)\nPSNR: {psnr_salt_pepper} dB')
    plt.axis('off')
    
    # 设置总标题和布局
    plt.suptitle('图像噪声添加实验：无人机轨迹在不同噪声下的退化', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存组合图像
    plt.savefig(os.path.join(output_dir, 'noise_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"组合图像已保存至: {os.path.join(output_dir, 'noise_comparison.png')}")
    
    # 保存原始图像
    plt.figure(figsize=(6, 6))
    plt.imshow(original_image, cmap='gray', vmin=0, vmax=255)
    plt.title('原始无人机轨迹图像', fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'original_trajectory.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"原始图像已保存至: {os.path.join(output_dir, 'original_trajectory.png')}")
    
    # 保存高斯噪声图像
    plt.figure(figsize=(6, 6))
    plt.imshow(gaussian_noisy_image, cmap='gray', vmin=0, vmax=255)
    plt.title(f'高斯噪声图像 (PSNR: {psnr_gaussian} dB)', fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gaussian_noise.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"高斯噪声图像已保存至: {os.path.join(output_dir, 'gaussian_noise.png')}")
    
    # 保存椒盐噪声图像
    plt.figure(figsize=(6, 6))
    plt.imshow(salt_pepper_noisy_image, cmap='gray', vmin=0, vmax=255)
    plt.title(f'椒盐噪声图像 (PSNR: {psnr_salt_pepper} dB)', fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'salt_pepper_noise.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"椒盐噪声图像已保存至: {os.path.join(output_dir, 'salt_pepper_noise.png')}")
    
    # 显示组合图像
    plt.show()

if __name__ == "__main__":
    main()