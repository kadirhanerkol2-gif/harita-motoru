/*
 * Harita Motoru v1.7.0-a4 — Hızlandırılmış Örtük Braun-Willett (2013) FastScape Çekirdeği (C99)
 *
 * Sıfır harici bağımlılık, tam belirlenimci (sabit işlem sırası):
 *   1) Barnes Priority-Flood (ikili min-yığın) -> doldurulmuş yüzey + topolojik yükseliş sırası
 *   2) Holmgren Çok-Yönlü İzotropik Akış (MFD, p=2.0) -> 45° ızgara önyargısını giderir, keskin sırtları korur
 *   3) Örtük Braun-Willett (2013) akarsu gücü aşınması (n=1, koşulsuz kararlı kapalı form)
 *   4) 9-noktalı izotropik yamaç ve denizaltı tortul yayınımı
 */

#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef struct {
    double val;
    int32_t idx;
} HeapNode;

static inline void heap_push(HeapNode *heap, int32_t *size, double val, int32_t idx) {
    int32_t i = (*size)++;
    while (i > 0) {
        int32_t p = (i - 1) >> 1;
        if (heap[p].val < val || (heap[p].val == val && heap[p].idx <= idx)) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i].val = val;
    heap[i].idx = idx;
}

static inline HeapNode heap_pop(HeapNode *heap, int32_t *size) {
    HeapNode top = heap[0];
    int32_t n = --(*size);
    if (n > 0) {
        HeapNode last = heap[n];
        int32_t i = 0;
        while (1) {
            int32_t l = (i << 1) + 1;
            if (l >= n) break;
            int32_t r = l + 1;
            int32_t s = l;
            if (r < n && (heap[r].val < heap[l].val || (heap[r].val == heap[l].val && heap[r].idx < heap[l].idx))) {
                s = r;
            }
            if (last.val < heap[s].val || (last.val == heap[s].val && last.idx <= heap[s].idx)) break;
            heap[i] = heap[s];
            i = s;
        }
        heap[i] = last;
    }
    return top;
}

/* Belirlenimci hafif hash tabanlı izotropik pertürbasyon [0.88, 1.12] */
static inline float det_jitter(int32_t idx, int32_t dir, uint32_t step_seed) {
    uint32_t x = (uint32_t)idx * 2654435761u ^ ((uint32_t)dir * 2246822519u) ^ (step_seed * 3266489917u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return 0.72f + 0.56f * ((float)(x & 0xFFFFu) / 65535.0f);
}

int fastscape_mfd_step(
    int32_t h,
    int32_t w,
    float *z_in,
    const float *uplift,
    const float *erod,
    float dt,
    float diff_k,
    float sea_diff_k,
    float sea_level,
    float m_exp,
    float cell_size,
    uint32_t step_seed,
    int32_t diff_substeps,
    float *z_out,
    float *acc_out
) {
    const int32_t N = h * w;
    static const int dy8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int dx8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static const float d8[8] = {
        1.0f, 1.0f, 1.0f, 1.0f,
        1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f
    };

    uint8_t *land = (uint8_t *)malloc((size_t)N);
    uint8_t *visited = (uint8_t *)malloc((size_t)N);
    double *filled = (double *)malloc((size_t)N * sizeof(double));
    int32_t *order_asc = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    HeapNode *heap = (HeapNode *)malloc((size_t)N * sizeof(HeapNode));
    if (!land || !visited || !filled || !order_asc || !heap) {
        free(land); free(visited); free(filled); free(order_asc); free(heap);
        return -1;
    }

    int32_t land_cnt = 0;
    for (int32_t i = 0; i < N; ++i) {
        uint8_t is_l = (z_in[i] > sea_level) ? 1 : 0;
        land[i] = is_l;
        visited[i] = is_l ? 0 : 1;
        filled[i] = (double)z_in[i];
        acc_out[i] = is_l ? 1.0f : 0.0f;
        z_out[i] = z_in[i];
        land_cnt += is_l;
    }
    if (land_cnt == 0) {
        free(land); free(visited); free(filled); free(order_asc); free(heap);
        return 0;
    }

    /* 1. Barnes Priority-Flood (kıyı ve harita sınırı tohumları) */
    int32_t heap_size = 0;
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int32_t idx = y * w + x;
            if (!land[idx]) continue;
            int is_seed = (y == 0 || y == h - 1 || x == 0 || x == w - 1);
            if (!is_seed) {
                for (int k = 0; k < 8; ++k) {
                    int32_t nidx = (y + dy8[k]) * w + (x + dx8[k]);
                    if (!land[nidx]) {
                        is_seed = 1;
                        break;
                    }
                }
            }
            if (is_seed) {
                visited[idx] = 1;
                heap_push(heap, &heap_size, filled[idx], idx);
            }
        }
    }

    int32_t ord_cnt = 0;
    const double eps = 1e-6;
    while (heap_size > 0) {
        HeapNode cur = heap_pop(heap, &heap_size);
        int32_t idx = cur.idx;
        double val = cur.val;
        order_asc[ord_cnt++] = idx;
        int32_t y = idx / w;
        int32_t x = idx - y * w;
        for (int k = 0; k < 8; ++k) {
            int32_t ny = y + dy8[k];
            int32_t nx = x + dx8[k];
            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
            int32_t nidx = ny * w + nx;
            if (!visited[nidx]) {
                visited[nidx] = 1;
                double nv = filled[nidx];
                if (nv <= val) {
                    nv = val + eps;
                    filled[nidx] = nv;
                }
                heap_push(heap, &heap_size, nv, nidx);
            }
        }
    }

    /* 2. Holmgren MFD (p=2.0) ile tam havza akış birikimi (yüksekten alçağa) */
    const float inv_cs = 1.0f / cell_size;
    for (int32_t oi = ord_cnt - 1; oi >= 0; --oi) {
        int32_t idx = order_asc[oi];
        int32_t y = idx / w;
        int32_t x = idx - y * w;
        double e0 = filled[idx];
        float wsum = 0.0f;
        float ws[8];
        int32_t nids[8];
        int n_down = 0;
        for (int k = 0; k < 8; ++k) {
            int32_t ny = y + dy8[k];
            int32_t nx = x + dx8[k];
            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
            int32_t nidx = ny * w + nx;
            double en = filled[nidx];
            if (en < e0) {
                float s = (float)((e0 - en) * (double)inv_cs / (double)d8[k]);
                float wt = powf(s, 1.50f) * det_jitter(idx, k, step_seed);
                ws[n_down] = wt;
                nids[n_down] = nidx;
                wsum += wt;
                n_down++;
            }
        }
        if (wsum > 0.0f) {
            float ai = acc_out[idx];
            float inv_w = ai / wsum;
            for (int j = 0; j < n_down; ++j) {
                acc_out[nids[j]] += ws[j] * inv_w;
            }
        }
    }

    /* 3. Örtük Braun-Willett (2013) FastScape güncellemesi (alçaktan yükseğe) */
    const float cs2 = cell_size * cell_size;
    for (int32_t oi = 0; oi < ord_cnt; ++oi) {
        int32_t idx = order_asc[oi];
        int32_t y = idx / w;
        int32_t x = idx - y * w;
        double e0 = filled[idx];
        float wsum = 0.0f;
        float h_down_sum = 0.0f;
        float d_eff_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int32_t ny = y + dy8[k];
            int32_t nx = x + dx8[k];
            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
            int32_t nidx = ny * w + nx;
            double en = filled[nidx];
            if (en < e0) {
                float s = (float)((e0 - en) * (double)inv_cs / (double)d8[k]);
                float wt = powf(s, 1.50f) * det_jitter(idx, k, step_seed);
                wsum += wt;
                float zn = land[nidx] ? z_out[nidx] : sea_level;
                h_down_sum += wt * zn;
                d_eff_sum += wt * (cell_size * d8[k]);
            }
        }
        float z_cur = 0.94f * z_in[idx] + 0.06f * (float)e0;
        if (wsum > 0.0f) {
            float h_down = h_down_sum / wsum;
            float d_eff = d_eff_sum / wsum;
            float area_p = acc_out[idx] * cs2;
            if (area_p < 1e-4f) area_p = 1e-4f;
            float alpha = dt * erod[idx] * powf(area_p, m_exp) / d_eff;
            float z_new = (z_cur + dt * uplift[idx] + alpha * h_down) / (1.0f + alpha);
            if (z_new < sea_level + 1e-4f) z_new = sea_level + 1e-4f;
            z_out[idx] = z_new;
        } else {
            float z_new = z_cur + dt * uplift[idx];
            if (z_new < sea_level + 1e-4f) z_new = sea_level + 1e-4f;
            z_out[idx] = z_new;
        }
    }

    /* 4. 9-noktalı izotropik yamaç ve denizaltı tortul yayınımı */
    if ((diff_k > 0.0f || sea_diff_k > 0.0f) && diff_substeps > 0) {
        float *tmp = (float *)malloc((size_t)N * sizeof(float));
        if (tmp) {
            for (int ss = 0; ss < diff_substeps; ++ss) {
                for (int32_t y = 0; y < h; ++y) {
                    int32_t ym = (y > 0) ? (y - 1) : 0;
                    int32_t yp = (y < h - 1) ? (y + 1) : (h - 1);
                    for (int32_t x = 0; x < w; ++x) {
                        int32_t xm = (x > 0) ? (x - 1) : 0;
                        int32_t xp = (x < w - 1) ? (x + 1) : (w - 1);
                        int32_t idx = y * w + x;
                        float zc = z_out[idx];
                        /* Kıyı Dirichlet sınırı: kara ve deniz yayınımı kıyıda deniz seviyesine bağlanır.
                           Kara komşusu denizdeyse (ya da tersi) o komşu deniz seviyesi sayılır; böylece kara
                           denizin derinliğiyle aşağı çekilmez, deniz de karanın yüksekliğiyle yukarı itilmez. */
                        const int32_t nb[8] = { ym * w + x, yp * w + x, y * w + xm, y * w + xp,
                                                ym * w + xm, ym * w + xp, yp * w + xm, yp * w + xp };
                        float zn8[8];
                        for (int k = 0; k < 8; ++k) {
                            int32_t q = nb[k];
                            zn8[k] = (land[q] == land[idx]) ? z_out[q] : sea_level;
                        }
                        float card = zn8[0] + zn8[1] + zn8[2] + zn8[3];
                        float diag = zn8[4] + zn8[5] + zn8[6] + zn8[7];
                        float lap = 0.20f * card + 0.05f * diag - zc;
                        if (land[idx]) {
                            float zn = zc + diff_k * lap;
                            tmp[idx] = (zn < sea_level + 1e-4f) ? (sea_level + 1e-4f) : zn;
                        } else {
                            float zn = zc + sea_diff_k * lap;
                            tmp[idx] = (zn > sea_level - 1e-4f) ? (sea_level - 1e-4f) : zn;
                        }
                    }
                }
                memcpy(z_out, tmp, (size_t)N * sizeof(float));
            }
            free(tmp);
        }
    }

    free(land);
    free(visited);
    free(filled);
    free(order_asc);
    free(heap);
    return 0;
}

/*
 * a5 / Aşama 2 — Hidrolojik yönlendirme (tek akış ağacı)
 *   1) Barnes öncelikli taşkın: denize komşu kara hücrelerinden başlar; doldurulmuş yüzey (filled) ve
 *      yükselen işlem sırası (order) üretir. Doldurulan çukurlar göl adayıdır.
 *   2) Her kara hücresi, doldurulmuş yüzeyde en dik inen komşusuna akar (D8, köşegen için √2).
 *      Denize komşu hücrelerde alıcı deniz hücresidir. Sonuç bir ağaçtır: her hücrenin tek alıcısı var.
 *   recv[i] = -1: deniz hücresi ya da harita kenarı.
 */
int hydro_route(int32_t h, int32_t w, const float *z, float *filled_out, int32_t *recv, int32_t *order_out, int32_t *n_order)
{
    const int32_t N = h * w;
    static const int dy8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int dx8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static const double dd8[8] = {1.0, 1.0, 1.0, 1.0, 1.41421356, 1.41421356, 1.41421356, 1.41421356};
    uint8_t *visited = (uint8_t *)malloc((size_t)N);
    double *filled = (double *)malloc((size_t)N * sizeof(double));
    HeapNode *heap = (HeapNode *)malloc((size_t)N * sizeof(HeapNode));
    if (!visited || !filled || !heap) { free(visited); free(filled); free(heap); return -1; }
    int32_t heap_size = 0, cnt = 0;
    for (int32_t i = 0; i < N; ++i) {
        filled[i] = (double)z[i];
        recv[i] = -1;
        visited[i] = (z[i] > 0.0f) ? 0 : 1;
    }
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int32_t idx = y * w + x;
            if (visited[idx]) continue;
            int seed = (y == 0 || y == h - 1 || x == 0 || x == w - 1);
            for (int k = 0; k < 8 && !seed; ++k) {
                int32_t ny = y + dy8[k], nx = x + dx8[k];
                if (ny >= 0 && ny < h && nx >= 0 && nx < w && z[ny * w + nx] <= 0.0f) seed = 1;
            }
            if (seed) { visited[idx] = 1; heap_push(heap, &heap_size, filled[idx], idx); }
        }
    }
    const double eps = 1e-7;
    while (heap_size > 0) {
        HeapNode cur = heap_pop(heap, &heap_size);
        int32_t idx = cur.idx;
        order_out[cnt++] = idx;
        int32_t y = idx / w, x = idx - y * w;
        for (int k = 0; k < 8; ++k) {
            int32_t ny = y + dy8[k], nx = x + dx8[k];
            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
            int32_t nidx = ny * w + nx;
            if (!visited[nidx]) {
                visited[nidx] = 1;
                if (filled[nidx] <= cur.val + eps) filled[nidx] = cur.val + eps;
                heap_push(heap, &heap_size, filled[nidx], nidx);
            }
        }
    }
    /* En dik iniş alıcısı (doldurulmuş yüzeyde); denize komşu hücre denize akar */
    for (int32_t oi = 0; oi < cnt; ++oi) {
        int32_t idx = order_out[oi];
        int32_t y = idx / w, x = idx - y * w;
        double best = 0.0; int32_t br = -1; int sea_k = -1; double sea_d = 9.0;
        for (int k = 0; k < 8; ++k) {
            int32_t ny = y + dy8[k], nx = x + dx8[k];
            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
            int32_t nidx = ny * w + nx;
            if (z[nidx] <= 0.0f) { if (dd8[k] < sea_d) { sea_d = dd8[k]; sea_k = k; } continue; }
            double s = (filled[idx] - filled[nidx]) / dd8[k];
            if (s > best) { best = s; br = nidx; }
        }
        if (sea_k >= 0) br = (y + dy8[sea_k]) * w + (x + dx8[sea_k]);
        recv[idx] = br;
    }
    for (int32_t i = 0; i < N; ++i) filled_out[i] = (float)filled[i];
    *n_order = cnt;
    free(visited); free(filled); free(heap);
    return 0;
}

/* Akış birikimi: yüksekten alçağa (order tersten), acc[i] = weight[i] + Σ yukarı akış. sink[i]!=0 ise aktarılmaz. */
int hydro_accumulate(int32_t n_order, const int32_t *order, const int32_t *recv, const uint8_t *sink, float *acc)
{
    for (int32_t oi = n_order - 1; oi >= 0; --oi) {
        int32_t i = order[oi];
        int32_t r = recv[i];
        if (r >= 0 && !sink[i]) acc[r] += acc[i];
    }
    return 0;
}

/* Alıcı dizisinden topolojik sıra (Kahn): order_out[0] en aşağı akış, sonu en yukarı akış.
   hydro_accumulate ile aynı sözleşme (sondan başa işlenir). Döngü varsa -2 döner. */
int hydro_order(int32_t N, const int32_t *recv, const uint8_t *active, int32_t *order_out, int32_t *n_out)
{
    int32_t *indeg = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    int32_t *queue = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!indeg || !queue) { free(indeg); free(queue); return -1; }
    int32_t n_act = 0;
    for (int32_t i = 0; i < N; ++i) {
        if (!active[i]) continue;
        ++n_act;
        int32_t r = recv[i];
        if (r >= 0 && active[r]) indeg[r]++;
    }
    int32_t head = 0, tail = 0;
    for (int32_t i = 0; i < N; ++i) if (active[i] && indeg[i] == 0) queue[tail++] = i;
    while (head < tail) {
        int32_t i = queue[head++];
        int32_t r = recv[i];
        if (r >= 0 && active[r]) { if (--indeg[r] == 0) queue[tail++] = r; }
    }
    /* queue: yukarı akıştan aşağıya; ters çevir */
    for (int32_t k = 0; k < tail; ++k) order_out[k] = queue[tail - 1 - k];
    *n_out = tail;
    free(indeg); free(queue);
    return (tail == n_act) ? 0 : -2;
}
