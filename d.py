import pandas as pd
import numpy as np
import random
import time

# 1. VERİ OKUMA VE TEMİZLEME
try:
    # utf-16 ve \t (tab) ayırıcı senin dosyanın özel formatı
    file = pd.read_csv("durak-listesi-ve-koordinatlar.csv", encoding="utf-16", sep="\t")
    
    # Virgülleri noktaya çevir ve sayıya dönüştür
    file['ENLEM'] = pd.to_numeric(file['ENLEM'].astype(str).str.replace(',', '.'), errors='coerce')
    file['BOYLAM'] = pd.to_numeric(file['BOYLAM'].astype(str).str.replace(',', '.'), errors='coerce')
    
    # Hatalı/Boş satırları temizle
    file.dropna(subset=['ENLEM', 'BOYLAM'], inplace=True)
    file.reset_index(drop=True, inplace=True)
    
    durak_ids = file["DURAK ID"].values
    lats = file['ENLEM'].values
    lons = file['BOYLAM'].values
    n = len(durak_ids)
    
    if n == 0:
        print("Hata: İşlenecek durak verisi bulunamadı.")
        exit()
except Exception as e:
    print(f"Dosya okuma hatası: {e}")
    exit()

# 2. VEKTÖRİZE MESAFE HESAPLAMA (Çok Daha Hızlı)
def calculate_distance_matrix_fast(lats, lons):
    lats_rad = np.radians(lats)
    lons_rad = np.radians(lons)
    
    dlat = lats_rad[:, np.newaxis] - lats_rad
    dlon = lons_rad[:, np.newaxis] - lons_rad
    
    a = np.sin(dlat / 2.0)**2 + np.cos(lats_rad[:, np.newaxis]) * np.cos(lats_rad) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c  # Dünya yarıçapı km

print(f"{n} durak için mesafe matrisi hesaplanıyor...")
distance_matrix = calculate_distance_matrix_fast(lats, lons)

# 3. IWD PARAMETRELERİ
n_drops = 10
n_iterations = 100
initial_velocity = 100.0
a_param, b_param, c_param = 1.0, 0.01, 1.0
rho = 0.9  # Toprak güncelleme oranı
soil = np.ones((n, n)) * 1000.0

# 4. HIZLANDIRILMIŞ FONKSİYONLAR
def select_next_node_fast(current, visited_set, soil, n):
    # Tüm düğümlerden gidilenleri çıkar
    all_nodes = np.arange(n)
    # Maskeleme ile gidilmemiş olanları bul
    mask = np.ones(n, dtype=bool)
    mask[list(visited_set)] = False
    available_indices = all_nodes[mask]
    
    if available_indices.size == 0:
        return None
        
    # Arzu değerlerini hesapla
    s_values = soil[current, available_indices]
    desirabilities = 1.0 / (s_values + 0.01)
    
    # Olasılıkları normalize et
    probs = desirabilities / np.sum(desirabilities)
    
    return np.random.choice(available_indices, p=probs)

def update_soil_fast(soil, path, times):
    path = np.array(path)
    idx_from = path[:-1]
    idx_to = path[1:]
    
    # Vektörel toprak değişimi hesabı
    delta_soils = a_param / (b_param + c_param * np.array(times)**2)
    
    # Mevcut toprak değerlerini güncelle
    current_soils = soil[idx_from, idx_to]
    new_soils = (1 - rho) * current_soils + rho * delta_soils
    
    soil[idx_from, idx_to] = new_soils
    soil[idx_to, idx_from] = new_soils

# 5. ANA DÖNGÜ
best_path = None
best_cost = float("inf")

start_time = time.time()

for it in range(n_iterations):
    for drop in range(n_drops):
        current = random.randint(0, n - 1)
        visited = [current]
        visited_set = {current} # Hızlı arama için set kullanıyoruz
        velocity = initial_velocity
        times = []

        while len(visited) < n:
            next_node = select_next_node_fast(current, visited_set, soil, n)
            if next_node is None: break
            
            dist = distance_matrix[current, next_node]
            move_time = dist / velocity
            
            # Hız güncelleme
            velocity += 1.0 / (0.01 + soil[current, next_node])
            
            times.append(move_time)
            visited.append(next_node)
            visited_set.add(next_node)
            current = next_node

        if len(visited) == n:
            # Maliyet hesabı (vektörel)
            path_arr = np.array(visited)
            cost = np.sum(distance_matrix[path_arr[:-1], path_arr[1:]])
            
            if cost < best_cost:
                best_cost = cost
                best_path = visited[:]
            
            update_soil_fast(soil, visited, times)
            
    if (it + 1) % 10 == 0:
        print(f"İterasyon {it+1}/{n_iterations} tamamlandı. En iyi mesafe: {best_cost:.2f} km")

end_time = time.time()

# 6. SONUÇLAR
print("\n" + "="*30)
print(f"İşlem Süresi: {end_time - start_time:.24s} saniye")
print(f"Toplam Mesafe: {best_cost:.3f} km")
if best_path:
    print(f"Başlangıç Durağı: {durak_ids[best_path[0]]}")
    print(f"Bitiş Durağı: {durak_ids[best_path[-1]]}")
    # Çok uzun çıktı olmaması için ilk 10 durağı gösterelim
    print(f"Yol Örneği (İlk 10): {[durak_ids[i] for i in best_path[:10]]}")
print("="*30)