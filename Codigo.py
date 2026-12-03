#Configuracion de base de datos desde productos crudos satelitales hasta tensores para pyTprch#



import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from pyproj import Transformer

# 1. PARÁMETROS GLOBALES
RES, LADO = 30, 9000
N = LADO // RES  # 300 píxeles por lado

CODIGOS_USO = [1, 2, 3, 4, 5, 6]
UMBRAL = 0.27


# 2. FUNCIONES ESPACIALES
def grilla(lon, lat, epsg):
    a_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    cx, cy = a_utm.transform(lon, lat)
    # esquina superior izquierda, anclada a múltiplos de RES
    x0 = np.floor((cx - LADO / 2) / RES) * RES
    y0 = np.ceil((cy + LADO / 2) / RES) * RES
    return from_origin(x0, y0, RES, RES), x0, y0, cx, cy


def leer_en_grilla(ruta, transform, epsg, metodo=Resampling.bilinear):
    destino = np.full((N, N), np.nan, dtype=np.float32)
    with rasterio.open(ruta) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=destino,
            dst_transform=transform,
            dst_crs=f'EPSG:{epsg}',
            resampling=metodo,
            dst_nodata=np.nan,
        )
    return destino


def cobertura_en_grilla(gdf, col_uso, transform, epsg, x0, y0, codigos):
    # 1) reproyectar el vector a UTM y recortar a la ventana (rápido)
    g = gdf.to_crs(epsg).cx[x0:x0 + LADO, y0 - LADO:y0]
    formas = [
        (geom, int(c))
        for geom, c in zip(g.geometry, g[col_uso])
        if geom is not None
    ]
    clase = rasterize(
        formas, out_shape=(N, N), transform=transform, fill=0, dtype='uint8'
    )
    # 2) one-hot: un canal por clase
    return np.stack([(clase == c).astype('float32') for c in codigos])


def dem_en_grilla(rutas_dem, transform, epsg):
    # Acepta tanto una lista de rutas (mosaico DEM) como una ruta única (str)
    if isinstance(rutas_dem, str):
        rutas_dem = [rutas_dem]
    dem = np.full((N, N), np.nan, dtype=np.float32)
    for r in rutas_dem:
        parcial = leer_en_grilla(r, transform, epsg)
        vacio = np.isnan(dem)
        dem[vacio] = parcial[vacio]
    return dem


def pendiente_y_orientacion(dem):
    d_fila, d_col = np.gradient(dem, RES)
    pendiente = np.degrees(np.arctan(np.hypot(d_fila, d_col)))
    orient = np.degrees(np.arctan2(-d_col, d_fila)) % 360
    sen, cos = np.sin(np.radians(orient)), np.cos(np.radians(orient))
    plano = pendiente < 1
    sen[plano] = 0
    cos[plano] = 0
    return (
        pendiente.astype('float32'),
        sen.astype('float32'),
        cos.astype('float32'),
    )


# 3. PREPARACIÓN Y VALIDACIÓN DE CADA INCENDIO
def preparar_incendio(f, rutas, gdf_cob, umbral=UMBRAL, carpeta='dataset'):
    epsg = int(f['epsg'])
    transform, x0, y0, cx, cy = grilla(f['lon'], f['lat'], epsg)

    # terreno
    dem = dem_en_grilla(rutas['dem'], transform, epsg)
    pend, o_sin, o_cos = pendiente_y_orientacion(dem)

    # cobertura (one-hot, 6 canales)
    cob = cobertura_en_grilla(
        gdf_cob, rutas['col_uso'], transform, epsg, x0, y0, CODIGOS_USO
    )

    # ignición: distancia y diferencia de elevación
    j_ign = int((cx - x0) // RES)
    i_ign = int((y0 - cy) // RES)
    filas, cols = np.indices((N, N))
    dist = (np.hypot(filas - i_ign, cols - j_ign) * RES).astype('float32')
    dif_elev = (dem - dem[i_ign, j_ign]).astype('float32')

    # etiqueta (limpiando posibles valores centinela -9999 de GEE)
    dnbr = leer_en_grilla(rutas['dnbr'], transform, epsg)
    dnbr = np.where((dnbr < -2) | (dnbr > 2), np.nan, dnbr)

    valido = ~np.isnan(dnbr) & ~np.isnan(dem)
    y = (dnbr >= umbral).astype('uint8')
    y[~valido] = 255

    # apilar (12 canales)
    X = np.concatenate([
        dem[None], pend[None], o_sin[None], o_cos[None],
        cob, dist[None], dif_elev[None],
    ]).astype('float32')

    nombres = (
        ['elevacion', 'pendiente', 'orient_sin', 'orient_cos']
        + [f'cob_{c}' for c in CODIGOS_USO]
        + ['dist', 'dif_elev']
    )

    os.makedirs(carpeta, exist_ok=True)
    np.savez_compressed(
        f'{carpeta}/incendio_{int(f["id"]):03d}.npz',
        X=X,
        y=y,
        dnbr=dnbr,
        valido=valido,
        nombres=np.array(nombres),
        epsg=epsg,
        id=int(f['id']),
    )
    return X, y, valido


def revisar(d, area_ha):
    X, y, valido = d['X'], d['y'], d['valido']
    avisos = []
    if np.isnan(X[:, valido]).mean() > 0.5:
        avisos.append('muchos NaN en X')
    if valido.mean() < 0.8:
        avisos.append('poca validez')
    util = y[valido]
    if len(np.unique(util)) < 2:
        avisos.append('etiqueta de una sola clase')
    ha = (util == 1).sum() * RES**2 / 1e4
    if not (0.5 <= ha / area_ha <= 2):
        avisos.append(f'área dNBR {ha:.0f} ha vs CONAF {area_ha:.0f} ha')
    return avisos 


#pipline de ejecucion 

#cargar tabla de puntos y capa vectorial de cobertura 
df_incendios = pd.read_csv('/Users/santiagotironi/Downloads/ANN.incendios/puntosignicion.csv')

df_incendios = df_incendios.rename(columns={
    'fid': 'id',
    'coord_operativas_lon': 'lon',
    'coord_operativas_lat': 'lat',
})
if 'epsg' not in df_incendios.columns:
   df_incendios['epsg'] = 32719 

rutas_gpkg = {
    5: '/Users/santiagotironi/Downloads/ANN.incendios/Cobertura_id5.gpkg',
    9: '/Users/santiagotironi/Downloads/ANN.incendios/Cobertura_id9.gpkg',
    10: '/Users/santiagotironi/Downloads/ANN.incendios/cobertura_id10.gpkg',
}

rutas_dnbr = {
    5: '/Users/santiagotironi/Downloads/ANN.incendios/Ventana_2_id_5_utm_19.tif',
    9: '/Users/santiagotironi/Downloads/ANN.incendios/ventana_3_id9_utm_19.tif',
    10: '/Users/santiagotironi/Downloads/ANN.incendios/Ventana_1_id_10_utm_19.tif',
}

rutas_dem = {
    5: '/Users/santiagotironi/Downloads/ANN.incendios/dem_ventana2.tif',
    9: '/Users/santiagotironi/Downloads/ANN.incendios/dem_ventana3.tif',
    10: '/Users/santiagotironi/Downloads/ANN.incendios/dem_ventana1.tif',
}

carpeta_salida = '/Users/santiagotironi/Downloads/ANN.incendios/dataset'

for _, f in df_incendios.iterrows():
    inc_id = int(f['id'])
    gdf_cob_i = gpd.read_file(rutas_gpkg[inc_id])

    rutas_i = {
        'dem': rutas_dem[inc_id],
        'dnbr': rutas_dnbr[inc_id],
        'col_uso': 'ID_USO',   
    }
    X, y, valido = preparar_incendio(f, rutas_i, gdf_cob_i, carpeta=carpeta_salida)

    ruta_npz = f'{carpeta_salida}/incendio_{inc_id:03d}.npz'
    datos = np.load(ruta_npz)
    col_area = 'superficie_total' if 'superficie_total' in df_incendios.columns else 'area_ha'
    avisos = revisar(datos, area_ha=f[col_area])

    print(f"Incendio {inc_id:03d} -> X: {X.shape} | Validez: {valido.mean():.1%} | Avisos: {avisos}")


#red neuronal convolucional para segmentacion de incendios forestales (prueba 3 incendios)
import os
import glob
import json
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


# 1. LIMPIEZA Y ESTADÍSTICAS DE NORMALIZACIÓN

# Canales continuos: 0=elevacion, 1=pendiente, 10=dist, 11=dif_elev
# (Los canales 2,3 son sin/cos [-1,1] y 4..9 son one-hot [0,1], no se escalan)
CANALES_CONT = [0, 1, 10, 11]


def limpiar_canales(X):
    X = X.copy()
    # Detectar valores centinela NoData en el DEM (ej. -9999 o -32768)
    dem_invalido = (X[0] < -100) | (X[0] > 7000) | ~np.isfinite(X[0])
    if dem_invalido.any():
        mediana_dem = np.nanmedian(np.where(dem_invalido, np.nan, X[0]))
        X[0][dem_invalido] = mediana_dem
        X[1][dem_invalido] = 0.0   # pendiente
        X[11][dem_invalido] = 0.0  # dif_elev

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def calcular_estadisticas(carpeta, ids_train):
    valores = [[] for _ in CANALES_CONT]
    for inc_id in ids_train:
        d = np.load(f'{carpeta}/incendio_{inc_id:03d}.npz')
        X = limpiar_canales(d['X'])
        valido = d['valido'] & (d['X'][0] >= -100) & (d['X'][0] <= 7000)
        for k, c in enumerate(CANALES_CONT):
            valores[k].append(X[c][valido])
    medias = np.array([np.concatenate(v).mean() for v in valores], dtype=np.float32)
    stds   = np.array([np.concatenate(v).std() + 1e-6 for v in valores], dtype=np.float32)
    print("Medias train:", medias)
    print("Stds train:  ", stds)
    return medias, stds



# 2. DATASET DE PYTORCH

class FireGridDataset(Dataset):
    def __init__(self, carpeta, ids, medias, stds, augment=False):
        super().__init__()
        self.carpeta = carpeta
        self.ids = ids
        self.medias = medias
        self.stds = stds
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        inc_id = self.ids[idx]
        d = np.load(f'{self.carpeta}/incendio_{inc_id:03d}.npz')
        X = limpiar_canales(d['X'])
        y = d['y'].copy()

        # Enmascarar en 'y' cualquier píxel donde el DEM tuviera NoData oculto
        dem_invalido = (d['X'][0] < -100) | (d['X'][0] > 7000) | ~np.isfinite(d['X'][0])
        y[dem_invalido] = 255

        # Normalizar solo los 4 canales continuos
        for k, c in enumerate(CANALES_CONT):
            X[c] = (X[c] - self.medias[k]) / self.stds[k]

        # Data augmentation espacial (rotaciones de 90° y flips)
        if self.augment:
            k_rot = np.random.randint(0, 4)
            X = np.ascontiguousarray(np.rot90(X, k_rot, axes=(1, 2)))
            y = np.ascontiguousarray(np.rot90(y, k_rot, axes=(0, 1)))
            if np.random.rand() > 0.5:
                X = np.ascontiguousarray(np.flip(X, axis=2))
                y = np.ascontiguousarray(np.flip(y, axis=1))

        return torch.from_numpy(X).float(), torch.from_numpy(y).long()



# 3. CARGAR (O CREAR) SPLITS Y DATALOADERS

carpeta = '/Users/santiagotironi/Downloads/ANN.incendios/dataset'
ruta_splits = '/Users/santiagotironi/Downloads/ANN.incendios/splits.json'

if not os.path.exists(ruta_splits):
    archivos = sorted(glob.glob(f'{carpeta}/incendio_*.npz'))
    ids_disp = [int(os.path.basename(a).split('_')[1].split('.')[0]) for a in archivos]

    if len(ids_disp) <= 5:
        splits = {
            'train': ids_disp[:-1],
            'val':   ids_disp[-1:],
            'test':  ids_disp[-1:],
        }
    else:
        rng = np.random.default_rng(0)
        rng.shuffle(ids_disp)
        n_train = int(0.7 * len(ids_disp))
        n_val = int(0.15 * len(ids_disp))
        splits = {
            'train': ids_disp[:n_train],
            'val':   ids_disp[n_train:n_train + n_val],
            'test':  ids_disp[n_train + n_val:],
        }

    with open(ruta_splits, 'w') as f:
        json.dump(splits, f, indent=2)
    print("Archivo splits.json creado automáticamente:", splits)

with open(ruta_splits) as f:
    splits = json.load(f)

medias, stds = calcular_estadisticas(carpeta, splits['train'])

train_ds = FireGridDataset(carpeta, splits['train'], medias, stds, augment=True)
test_ds  = FireGridDataset(carpeta, splits['test'],  medias, stds, augment=False)

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=2, shuffle=False)

for X_b, y_b in train_loader:
    print("Lote X:", X_b.shape, X_b.dtype, "| Lote y:", y_b.shape, y_b.dtype)
    break



# 4. ARQUITECTURA CNN (gaIAfireCNN)

class gaIAfireCNN(nn.Module):
    def __init__(self, in_channels=12, hidden_channels=32, out_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            # Bloque 1: captura relaciones locales (vecindad 3x3 = 90x90 m)
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),

            # Bloque 2: amplía el campo receptivo (padding=1 mantiene 300x300)
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),

            # Bloque 3: convolución dilatada para captar topografía a mayor escala
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),

            # Capa final 1x1: equivale a una capa lineal aplicada píxel a píxel
            nn.Conv2d(hidden_channels, out_classes, kernel_size=1)
        )

    def forward(self, x):
        return self.net(x)



# 5. HIPERPARÁMETROS, ENTRENAMIENTO Y EVALUACIÓN
# Usamos CPU por estabilidad con ignore_index=255 y alta velocidad en grillas 300x300
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Entrenando en:", device)

lr = 1e-3
epochs = 25
loss_fn = nn.CrossEntropyLoss(ignore_index=255)
model = gaIAfireCNN(in_channels=12, hidden_channels=32, out_classes=2).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)


def train(model=model, optimizer=optimizer, epochs=epochs, loss_fn=loss_fn):
    model.train()
    loss_lt = []
    for epoch in range(epochs):
        running_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            out = model(data)
            computed_loss = loss_fn(out, target)

            optimizer.zero_grad()
            computed_loss.backward()
            optimizer.step()

            running_loss += computed_loss.item()

        epoch_loss = running_loss / len(train_loader)
        loss_lt.append(epoch_loss)
        print(f"Epoch: {epoch + 1:02d} | train loss: {epoch_loss:.4f}")

    plt.plot(range(1, epochs + 1), loss_lt)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title(f"gaIAfireCNN Training Loss (Adam, lr={lr})")
    plt.show()

    ruta_pesos = '/Users/santiagotironi/Downloads/ANN.incendios/gaIAfireCNN.pt'
    torch.save(model.state_dict(), ruta_pesos)
    print("Modelo guardado en:", ruta_pesos)


def test(model=model, loss_fn=loss_fn):
    model.eval()
    correct_pixels = 0
    valid_pixels = 0
    computed_loss = 0.0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            out = model(data)
            computed_loss += loss_fn(out, target).item()

            _, preds = out.max(dim=1)  # [Batch, 300, 300]
            mask = (target != 255)     # Solo evaluar píxeles válidos
            correct_pixels += (preds[mask] == target[mask]).sum().item()
            valid_pixels += mask.sum().item()

    acc = (correct_pixels * 100.0) / valid_pixels
    print(f"Test loss: {computed_loss / len(test_loader):.4f} | Test pixel accuracy: {acc:.2f}%")


if __name__ == '__main__':
    train()
    test()

#visualizacion 

def comparar_dnbr_vs_pred(inc_id):
    model.eval()
    d = np.load(f'{carpeta}/incendio_{inc_id:03d}.npz')
    X_raw = limpiar_canales(d['X'])
    dnbr = d['dnbr'].copy()
    y_true = d['y'].copy()

    dem_invalido = (d['X'][0] < -100) | (d['X'][0] > 7000) | ~np.isfinite(d['X'][0])
    valido = (y_true != 255) & (~dem_invalido)

    # Normalizar entrada
    X_norm = X_raw.copy()
    for k, c in enumerate(CANALES_CONT):
        X_norm[c] = (X_norm[c] - medias[k]) / stds[k]

    # Inferencia
    tensor_x = torch.from_numpy(X_norm).float().unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        preds = logits.argmax(dim=1)[0].cpu().numpy()

    # Enmascarar píxeles sin dato
    dnbr_plot = np.where(valido, dnbr, np.nan)
    prob_plot = np.where(valido, probs, np.nan)

    # Graficar 2 paneles lado a lado
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=130)
    for ax in axes:
        ax.set_facecolor('#d9d9d9')
        ax.plot(150, 150, marker='*', color='cyan', markersize=10, markeredgecolor='black', label='Ignición')
        ax.set_xlabel('Píxeles X (30 m)')
    axes[0].set_ylabel('Píxeles Y (30 m)')

    # Panel izquierdo: dNBR observado + contorno real (y == 1)
    im1 = axes[0].imshow(dnbr_plot, cmap='RdYlBu_r', vmin=-0.2, vmax=0.8)
    axes[0].contour(np.where(valido, y_true, 0), levels=[0.5], colors='black', linewidths=1.2)
    axes[0].set_title(f'dNBR Observado (contorno: dNBR >= 0.27)\nIncendio ID {inc_id:03d}')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04, label='dNBR')

    # Panel derecho: Predicción CNN (probabilidad + contorno binario)
    im2 = axes[1].imshow(prob_plot, cmap='inferno', vmin=0, vmax=1)
    axes[1].contour(np.where(valido, preds, 0), levels=[0.5], colors='white', linewidths=1.2)
    axes[1].set_title(f'Predicción gaIAfireCNN (contorno: p >= 0.5)\nIncendio ID {inc_id:03d}')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04, label='Probabilidad quemado')

    plt.tight_layout()
    ruta_fig = f'/Users/santiagotironi/Downloads/ANN.incendios/comparacion_dnbr_{inc_id:03d}.png'
    plt.savefig(ruta_fig, bbox_inches='tight')
    plt.show()
    print(f"Guardado en: {ruta_fig}")

# Ejecutar para los incendios de prueba
for inc_id in splits['test']:
    comparar_dnbr_vs_pred(inc_id)
