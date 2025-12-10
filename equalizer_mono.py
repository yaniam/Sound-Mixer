"""
Equalizador de 5 Bandas em Tempo Real (Versão Mono)
====================================================
Implementação académica usando:
- Método da Janela (Window Method) com Janela de Hamming
- Função sinc para respostas ao impulso
- Otimização por soma de convolução (kernel único)
- Streaming de áudio com PyAudio
- GUI com CustomTkinter

NOTA: Esta versão usa implementações manuais das funções matemáticas
para fins educacionais, evitando funções numpy simplificadas.
"""

import numpy as np
from numba import jit, complex128
import threading
import queue
from collections import deque
import time

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pyaudio
from pydub import AudioSegment
import os

# Configurar ffmpeg para Windows (ajuste o caminho se necessário)
if os.name == 'nt':
    # Tentar caminhos comuns do ffmpeg no Windows
    ffmpeg_paths = [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\Users\ian_m\scoop\shims",
    ]
    for path in ffmpeg_paths:
        if os.path.exists(os.path.join(path, "ffmpeg.exe")):
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            break


# =============================================================================
# CONFIGURAÇÕES GLOBAIS
# =============================================================================
FS = 44100              # Frequência de amostragem
M = 201                 # Tamanho do filtro (ímpar para simetria)
NYQUIST = FS / 2
CHUNK_SIZE = 2048       # Tamanho do bloco de áudio
OVERLAP = M - 1         # Overlap para convolução (Overlap-Add)

# Frequências centrais das 5 bandas do equalizador (Hz)
BAND_CENTERS = [100, 330, 1000, 3300, 10000]
BAND_LABELS = ["100 Hz", "330 Hz", "1 kHz", "3.3 kHz", "10 kHz"]

# Frequências de corte calculadas como a média entre centros adjacentes:
# - Corte entre banda 1 e 2: (100 + 330) / 2 = 215 Hz
# - Corte entre banda 2 e 3: (330 + 1000) / 2 = 665 Hz
# - Corte entre banda 3 e 4: (1000 + 3300) / 2 = 2150 Hz
# - Corte entre banda 4 e 5: (3300 + 10000) / 2 = 6650 Hz
def calculate_band_cuts():
    """Calcula as frequências de corte como média entre centros adjacentes."""
    cuts = [0]  # Primeira banda começa em 0 Hz
    for i in range(len(BAND_CENTERS) - 1):
        cut = (BAND_CENTERS[i] + BAND_CENTERS[i + 1]) / 2
        cuts.append(cut)
    cuts.append(NYQUIST)  # Última banda vai até Nyquist
    return cuts

BAND_CUTS = calculate_band_cuts()
# BAND_CUTS = [0, 215.0, 665.0, 2150.0, 6650.0, 22050.0]

# Frequências centrais para o analisador de espectro (10 bandas)
SPECTRUM_BANDS = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


# =============================================================================
# IMPLEMENTAÇÕES MANUAIS DAS FUNÇÕES MATEMÁTICAS
# =============================================================================

@jit(nopython=True)
def sinc(x: float) -> float:
    # Função sinc normalizada: sinc(x) = sin(πx) / (πx)   

    if x == 0.0:
        return 1.0
    else:
        pi_x = np.pi * x
        return np.sin(pi_x) / pi_x


@jit(nopython=True)
def sinc_array(x_array: np.ndarray) -> np.ndarray:
    #Função sinc aplicada a um array.

    result = np.zeros(len(x_array))
    for i in range(len(x_array)):
        result[i] = sinc(x_array[i])
    return result


@jit(nopython=True)
def hamming_window(M: int) -> np.ndarray:
    #w[n] = 0.54 - 0.46 * cos(2πn / (M-1))

    window = np.zeros(M)
    for n in range(M):      
        window[n] = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (M - 1))

    return window


@jit(nopython=True)
def hanning_window(num_taps: int) -> np.ndarray:
    """
    Janela de Hanning (Hann) implementada manualmente.
    
    Fórmula do livro-texto:
    w[n] = 0.5 * (1 - cos(2πn / (M-1)))
    
    Também conhecida como "raised cosine window".
    
    Args:
        num_taps: Número de coeficientes da janela
        
    Returns:
        Array com os coeficientes da janela de Hanning
    """
    window = np.zeros(num_taps)
    for n in range(num_taps):
        # Fórmula: w[n] = 0.5 * (1 - cos(2πn / (M-1)))
        window[n] = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (num_taps - 1)))
    return window


@jit(nopython=True)
def convolution(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Convolução linear implementada manualmente (modo 'full').
    
    Fórmula do livro-texto:
    y[n] = Σ x[k] * h[n-k]  para k = 0 até M-1
    
    onde:
    - x[n] = sinal de entrada
    - h[n] = resposta ao impulso (kernel)
    - y[n] = sinal de saída
    - M = comprimento do kernel
    
    A convolução é a operação fundamental de filtragem digital:
    - Cada amostra de saída é a soma ponderada das amostras de entrada
    - Os pesos são dados pelo kernel (filtro)
    
    Args:
        signal: Sinal de entrada (comprimento N)
        kernel: Kernel/filtro (comprimento M)
        
    Returns:
        Sinal convoluído (comprimento N + M - 1)
    """
    N = len(signal)
    M = len(kernel)
    output_len = N + M - 1
    output = np.zeros(output_len)
    
    # Implementação clássica da convolução linear
    # y[n] = Σ x[k] * h[n-k] para k onde os índices são válidos
    for n in range(output_len):
        for k in range(M):
            # Índice no sinal: n - k
            signal_idx = n - k
            if signal_idx >= 0 and signal_idx < N:
                output[n] += signal[signal_idx] * kernel[k]
    
    return output


@jit(nopython=True)
def rms(signal: np.ndarray) -> float:
    """
    Calcula o RMS (Root Mean Square) de um sinal.
    
    Fórmula do livro-texto:
    RMS = sqrt(1/N * Σ x[n]²)
    
    O RMS representa a "potência média" do sinal.
    
    Args:
        signal: Sinal de entrada
        
    Returns:
        Valor RMS
    """
    N = len(signal)
    if N == 0:
        return 0.0
    
    sum_squares = 0.0
    for i in range(N):
        sum_squares += signal[i] * signal[i]
    
    return np.sqrt(sum_squares / N)


# =============================================================================
# FFT e IFFT (Algoritmo Cooley-Tukey Radix-2)
# =============================================================================
# A única diferença entre FFT e IFFT:
#   FFT:  twiddle = e^(-j*2π*k/N)  (expoente negativo)
#   IFFT: twiddle = e^(+j*2π*k/N)  (expoente positivo) + normalização por N

@jit(nopython=True, cache=True)
def fft(x):
    """FFT: X[k] = Σ x[n] * e^(-j*2π*k*n/N)"""
    N = len(x)
    if N <= 1:
        return x
    
    even = fft(x[0::2])
    odd = fft(x[1::2])
    
    combined = np.zeros(N, dtype=complex128)
    for k in range(N // 2):
        twiddle = np.exp(-2j * np.pi * k / N) * odd[k]  # Expoente NEGATIVO
        combined[k] = even[k] + twiddle
        combined[k + N // 2] = even[k] - twiddle
    
    return combined


@jit(nopython=True, cache=True)
def ifft(X):
    """IFFT: x[n] = (1/N) * Σ X[k] * e^(+j*2π*k*n/N)"""
    N = len(X)
    if N <= 1:
        return X
    
    even = ifft(X[0::2])
    odd = ifft(X[1::2])
    
    combined = np.zeros(N, dtype=complex128)
    for k in range(N // 2):
        twiddle = np.exp(+2j * np.pi * k / N) * odd[k]  # Expoente POSITIVO
        combined[k] = even[k] + twiddle
        combined[k + N // 2] = even[k] - twiddle
    
    return combined / 2.0  # Normalização: /2 em cada nível = /N no total


@jit(nopython=True, cache=True)
def fftfreq(n_fft, sample_spacing):
    """
    Calcula as frequências correspondentes aos bins da FFT (metade positiva).
    
    Fórmula do livro-texto:
    f[k] = k / (n * d)  para k = 0, 1, ..., n/2
    
    onde:
    - n = número de pontos da FFT
    - d = espaçamento entre amostras (1/sample_rate)
    - k = índice do bin de frequência
    
    Para sinais reais, usamos apenas a primeira metade do espectro
    porque a segunda metade é o conjugado simétrico.
    
    Args:
        n_fft: Tamanho da FFT
        sample_spacing: 1.0 / sample_rate
        
    Returns:
        Array com as frequências em Hz (metade positiva)
    """
    half_n = (n_fft // 2) + 1
    freqs = np.zeros(half_n)
    
    for k in range(half_n):
        # f = k * fs / N = k / (N * T) onde T = 1/fs
        freqs[k] = k / (n_fft * sample_spacing)
    
    return freqs


@jit(nopython=True, cache=True)
def next_power_of_2(n):
    """Retorna a próxima potência de 2 maior ou igual a n."""
    power = 1
    while power < n:
        power *= 2
    return power


@jit(nopython=True, cache=True)
def fft_convolve(signal, kernel):
    """
    Convolução via FFT (método rápido).
    
    Teorema da Convolução:
    x[n] * h[n]  ←→  X[k] · H[k]
    
    Convolução no tempo = Multiplicação na frequência
    
    Algoritmo:
    1. Zero-pad ambos para potência de 2 >= N + M - 1
    2. FFT de ambos
    3. Multiplicar ponto-a-ponto
    4. IFFT do resultado
    
    Complexidade: O(N log N) em vez de O(N × M)
    
    Args:
        signal: Sinal de entrada (comprimento N)
        kernel: Kernel/filtro (comprimento M)
        
    Returns:
        Sinal convoluído (comprimento N + M - 1)
    """
    N = len(signal)
    M = len(kernel)
    output_len = N + M - 1
    
    # Tamanho da FFT: próxima potência de 2
    fft_size = next_power_of_2(output_len)
    
    # Zero-padding do sinal
    signal_padded = np.zeros(fft_size, dtype=complex128)
    signal_padded[:N] = signal
    
    # Zero-padding do kernel
    kernel_padded = np.zeros(fft_size, dtype=complex128)
    kernel_padded[:M] = kernel
    
    # FFT de ambos
    Signal_fft = fft(signal_padded)
    Kernel_fft = fft(kernel_padded)
    
    # Multiplicação ponto-a-ponto no domínio da frequência
    # (equivalente à convolução no tempo)
    Result_fft = np.zeros(fft_size, dtype=complex128)
    for i in range(fft_size):
        Result_fft[i] = Signal_fft[i] * Kernel_fft[i]
    
    # IFFT para voltar ao domínio do tempo
    result = ifft(Result_fft)
    
    # Retornar apenas a parte real (para sinais reais) e o tamanho correto
    output = np.zeros(output_len)
    for i in range(output_len):
        output[i] = result[i].real
    
    return output


# =============================================================================
# MATEMÁTICA DOS FILTROS (Método da Janela com Sinc)
# =============================================================================

def sinc_bandpass_filter(fc_low: float, fc_high: float, num_taps: int) -> np.ndarray:

    n = np.arange(num_taps)
    center = (num_taps - 1) / 2.0
    
    # Normalizar frequências FS = 44100 Hz
    f_low_norm = fc_low / FS
    f_high_norm = fc_high / FS
    
    # Calcular argumento da sinc
    n_centered = n - center
    
    
    highcut = 2.0 * f_high_norm * sinc_array(2.0 * f_high_norm * n_centered)
    lowcut = 2.0 * f_low_norm * sinc_array(2.0 * f_low_norm * n_centered)
    h = highcut - lowcut
    
    return h


def apply_hamming_window(h: np.ndarray) -> np.ndarray:
    window = hamming_window(len(h))
    return h * window


def warmup_jit():
    """
    Pré-compila todas as funções JIT para evitar delay no primeiro play.
    Chamado uma vez na inicialização do programa.
    """
    print("Compilando funcoes JIT...")
    
    # Dados dummy para forçar compilação
    dummy_signal = np.zeros(256, dtype=np.float64)
    dummy_kernel = np.zeros(64, dtype=np.float64)
    dummy_complex = np.zeros(256, dtype=np.complex128)
    
    # Compilar cada função
    sinc(0.5)
    sinc_array(np.array([0.1, 0.2, 0.3]))
    hamming_window(64)
    hanning_window(64)
    convolution(dummy_signal, dummy_kernel)
    rms(dummy_signal)
    fft(dummy_complex)
    ifft(dummy_complex)
    fft_convolve(dummy_signal, dummy_kernel)
    next_power_of_2(100)
    fftfreq(256, 1.0/44100)
    
    print("Compilacao concluida!")


def create_base_filters() -> list:
    """
    Cria os 5 filtros base para o equalizador.
    
    Returns:
        Lista com 5 arrays numpy representando os filtros de cada banda
    """
    filters = []
    for i in range(5):
        h = sinc_bandpass_filter(BAND_CUTS[i], BAND_CUTS[i + 1], M)
        h = apply_hamming_window(h)
        filters.append(h)
    return filters


def combine_filters(base_filters: list, gains_db: list) -> np.ndarray:
    """
    Combina os 5 filtros base em um único kernel usando ganhos em dB.
    
    A otimização: h_total[n] = Σ(GanhoLinear_i * h_i[n])
    
    Conversão dB para linear (do livro-texto):
    GanhoLinear = 10^(GanhodB / 20)
    
    Args:
        base_filters: Lista com os 5 filtros base
        gains_db: Lista com os ganhos em dB para cada banda
        
    Returns:
        Array numpy com o filtro combinado
    """
    # Converter dB para ganho linear: A = 10^(dB/20)
    gains_linear = [10.0 ** (g / 20.0) for g in gains_db]
    
    # Soma ponderada dos filtros
    h_total = np.zeros(M)
    for i, (h, gain) in enumerate(zip(base_filters, gains_linear)):
        h_total += h * gain
    
    return h_total


# =============================================================================
# ENGINE DE ÁUDIO (Thread Separada) - VERSÃO MONO
# =============================================================================
class AudioEngine(threading.Thread):
    """
    Motor de áudio que roda em thread separada.
    Processa o áudio MONO em chunks e aplica o filtro combinado em tempo real.
    """
    
    def __init__(self, callback_spectrum=None):
        super().__init__(daemon=True)
        
        # PyAudio
        self.pa = pyaudio.PyAudio()
        self.stream = None
        
        # Estado
        self.running = False
        self.paused = True
        self.audio_data = None  # Array 1D (mono)
        self.audio_position = 0
        self.sample_rate = FS
        
        # Filtros
        self.base_filters = create_base_filters()
        self.gains_db = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.combined_filter = combine_filters(self.base_filters, self.gains_db)
        self.filter_lock = threading.Lock()
        
        # Buffer para overlap-add (apenas um buffer para mono)
        self.overlap_buffer = np.zeros(OVERLAP)
        
        # Callback para atualizar o espectro na GUI
        self.callback_spectrum = callback_spectrum
        self.output_buffer = deque(maxlen=8)  # Últimos chunks processados
        
        # Suavização do espectro (para evitar flickering)
        self.spectrum_smooth = np.zeros(10)
        self.spectrum_alpha = 0.3  # Fator de suavização
        
        # Queue para comandos
        self.command_queue = queue.Queue()
        
    def load_audio(self, filepath: str) -> bool:
        """Carrega um arquivo de áudio (MP3, WAV, etc.) e converte para MONO."""
        try:
            # Carregar com pydub
            audio = AudioSegment.from_file(filepath)
            
            # Converter para taxa de amostragem padrão
            audio = audio.set_frame_rate(FS)
            
            # Converter para MONO
            audio = audio.set_channels(1)
            
            self.sample_rate = audio.frame_rate
            
            # Converter para numpy array normalizado (-1.0 a 1.0)
            samples = np.array(audio.get_array_of_samples())
            
            # Normalizar baseado na profundidade de bits
            if audio.sample_width == 2:  # 16-bit
                samples = samples.astype(np.float64) / 32768.0
            elif audio.sample_width == 4:  # 32-bit
                samples = samples.astype(np.float64) / 2147483648.0
            else:
                samples = samples.astype(np.float64) / 256.0
            
            # Array 1D (mono)
            self.audio_data = samples
            self.audio_position = 0
            
            # Limpar buffer de overlap
            self.overlap_buffer = np.zeros(OVERLAP)
            
            return True
            
        except Exception as e:
            print(f"Erro ao carregar áudio: {e}")
            return False
    
    def update_gains(self, gains_db: list):
        """Atualiza os ganhos e recalcula o filtro combinado."""
        with self.filter_lock:
            self.gains_db = gains_db.copy()
            self.combined_filter = combine_filters(self.base_filters, self.gains_db)
    
    def _process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """
        Processa um chunk de áudio MONO aplicando o filtro combinado.
        Usa Overlap-Add para evitar artefatos nas bordas.
        
        Algoritmo (Filtragem via FFT + Overlap-Add):
        1. FFT do chunk e do filtro
        2. Multiplicar no domínio da frequência (teorema da convolução)
        3. IFFT para voltar ao tempo
        4. Overlap-Add para continuidade entre blocos
        
        Teorema da Convolução:
        x[n] * h[n]  ←→  X[k] · H[k]
        Convolução no tempo = Multiplicação na frequência
        """
        with self.filter_lock:
            h = self.combined_filter.copy()
        
        # Convolução via FFT (FFT → multiplicação → IFFT)
        filtered = fft_convolve(chunk, h)
        
        # Overlap-Add: adicionar o overlap do bloco anterior
        filtered[:OVERLAP] += self.overlap_buffer
        
        # Guardar o overlap para o próximo bloco
        self.overlap_buffer = filtered[CHUNK_SIZE:CHUNK_SIZE + OVERLAP].copy()
        
        # Retornar apenas o chunk do tamanho correto
        return filtered[:CHUNK_SIZE]
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback do PyAudio para streaming MONO."""
        try:
            if self.paused or self.audio_data is None:
                # Silêncio (mono)
                return (np.zeros(frame_count, dtype=np.float32).tobytes(), pyaudio.paContinue)
            
            # Pegar próximo chunk
            end_pos = self.audio_position + frame_count
            
            if self.audio_position >= len(self.audio_data):
                # Fim do áudio
                self.paused = True
                self.audio_position = 0
                return (np.zeros(frame_count, dtype=np.float32).tobytes(), pyaudio.paContinue)
            
            # Extrair chunk (com padding se necessário no final)
            if end_pos > len(self.audio_data):
                chunk = np.zeros(frame_count, dtype=np.float64)
                remaining = len(self.audio_data) - self.audio_position
                chunk[:remaining] = self.audio_data[self.audio_position:self.audio_position + remaining]
            else:
                chunk = self.audio_data[self.audio_position:end_pos].copy()
            
            self.audio_position = end_pos
            
            # Processar com equalização
            processed = self._process_chunk(chunk)
        except Exception as e:
            print(f"Erro no callback de audio: {e}")
            return (np.zeros(frame_count, dtype=np.float32).tobytes(), pyaudio.paContinue)
        
        # Clipar para evitar distorção (manual)
        for i in range(len(processed)):
            if processed[i] > 1.0:
                processed[i] = 1.0
            elif processed[i] < -1.0:
                processed[i] = -1.0
        
        # Guardar para análise de espectro
        self.output_buffer.append(processed.copy())
        
        return (processed.astype(np.float32).tobytes(), pyaudio.paContinue)
    
    def play(self):
        """Inicia ou retoma a reprodução."""
        self.paused = False
    
    def pause(self):
        """Pausa a reprodução."""
        self.paused = True
    
    def stop(self):
        """Para a reprodução e volta ao início."""
        self.paused = True
        self.audio_position = 0
        self.overlap_buffer = np.zeros(OVERLAP)
    
    def seek(self, position: float):
        """Vai para uma posição específica (0.0 a 1.0)."""
        if self.audio_data is not None:
            self.audio_position = int(position * len(self.audio_data))
            self.overlap_buffer = np.zeros(OVERLAP)
    
    def get_position(self) -> float:
        """Retorna a posição atual (0.0 a 1.0)."""
        if self.audio_data is None or len(self.audio_data) == 0:
            return 0.0
        return self.audio_position / len(self.audio_data)
    
    def get_duration(self) -> float:
        """Retorna a duração total em segundos."""
        if self.audio_data is None:
            return 0.0
        return len(self.audio_data) / self.sample_rate
    
    def get_current_time(self) -> float:
        """Retorna o tempo atual em segundos."""
        return self.audio_position / self.sample_rate
    
    def get_spectrum_data(self) -> np.ndarray:
        """
        Calcula o espectro de 10 bandas do sinal de saída.
        Retorna magnitudes normalizadas (0.0 a 1.0) para cada banda.
        Usa suavização temporal para evitar flickering.
        """
        if len(self.output_buffer) == 0:
            # Decay suave quando não há dados
            self.spectrum_smooth *= 0.8
            return self.spectrum_smooth.copy()
        
        # Concatenar múltiplos chunks para FFT mais estável
        try:
            chunks = list(self.output_buffer)
            if len(chunks) < 2:
                chunk = chunks[-1]
            else:
                # Usar os últimos 4 chunks para melhor resolução de frequência
                chunk = np.concatenate(chunks[-4:])
        except (IndexError, ValueError):
            self.spectrum_smooth *= 0.8
            return self.spectrum_smooth.copy()
        
        # Já é mono, não precisa converter
        mono = chunk
        
        # Verificar se o áudio está em silêncio total (usando RMS manual)
        rms_value = rms(mono)
        if rms_value < 0.001:
            # Decay suave para silêncio
            self.spectrum_smooth *= 0.7
            return self.spectrum_smooth.copy()
        
        # Aplicar janela de Hanning antes da FFT (usando implementação manual)
        window = hanning_window(len(mono))
        windowed = mono * window
        
        # FFT com zero-padding para melhor resolução
        # Usando implementação manual do algoritmo Cooley-Tukey Radix-2
        n_fft = 4096
        
        # Zero-padding para atingir n_fft amostras
        if len(windowed) < n_fft:
            padded = np.zeros(n_fft)
            padded[:len(windowed)] = windowed
        else:
            padded = windowed[:n_fft].copy()
        
        # FFT completa (não RFFT)
        complex_input = padded.astype(np.complex128)
        full_spectrum = fft(complex_input)
        
        # Para sinais reais, usar apenas a primeira metade (até Nyquist)
        half_n = (n_fft // 2) + 1
        fft_result = full_spectrum[:half_n]
        fft_magnitude = np.abs(fft_result)
        fft_freqs = fftfreq(n_fft, 1.0 / self.sample_rate)
        
        # Normalizar pelo tamanho da FFT para valores consistentes
        fft_magnitude = fft_magnitude / len(mono)
        
        # Calcular magnitude para cada banda
        band_magnitudes = np.zeros(10)
        
        # Definir limites das bandas do analisador
        spectrum_cuts = []
        for i, center_freq in enumerate(SPECTRUM_BANDS):
            if i == 0:
                low_freq = 20
            else:
                low_freq = (SPECTRUM_BANDS[i-1] + center_freq) / 2
            
            if i == len(SPECTRUM_BANDS) - 1:
                high_freq = NYQUIST
            else:
                high_freq = (center_freq + SPECTRUM_BANDS[i+1]) / 2
            
            spectrum_cuts.append((low_freq, high_freq))
        
        for i, (low_freq, high_freq) in enumerate(spectrum_cuts):
            # Encontrar índices correspondentes
            mask = (fft_freqs >= low_freq) & (fft_freqs <= high_freq)
            
            if np.any(mask):
                # Usar RMS para melhor representação de energia
                masked_values = fft_magnitude[mask]
                band_magnitudes[i] = rms(masked_values)
        
        # Converter para dB com referência FIXA
        ref_level = 0.001
        
        band_db = np.zeros(10)
        for i in range(10):
            if band_magnitudes[i] > 0:
                band_db[i] = 20.0 * np.log10(band_magnitudes[i] / ref_level + 1e-10)
            else:
                band_db[i] = -80.0
        
        # Range fixo: -20dB a +40dB (60dB de range dinâmico)
        band_normalized = np.zeros(10)
        for i in range(10):
            band_normalized[i] = (band_db[i] + 20.0) / 60.0
            if band_normalized[i] < 0.0:
                band_normalized[i] = 0.0
            elif band_normalized[i] > 1.0:
                band_normalized[i] = 1.0
        
        # Aplicar suavização temporal (exponential moving average)
        self.spectrum_smooth = (self.spectrum_alpha * band_normalized + 
                                (1 - self.spectrum_alpha) * self.spectrum_smooth)
        
        return self.spectrum_smooth.copy()
    
    def run(self):
        """Loop principal da thread de áudio."""
        try:
            # Abrir stream de áudio MONO
            self.stream = self.pa.open(
                format=pyaudio.paFloat32,
                channels=1,  # MONO
                rate=FS,
                output=True,
                frames_per_buffer=CHUNK_SIZE,
                stream_callback=self._audio_callback
            )
            
            self.running = True
            self.stream.start_stream()
            
            # Manter a thread viva
            while self.running:
                time.sleep(0.01)
            
            # Cleanup
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
        except Exception as e:
            print(f"Erro ao iniciar stream de audio: {e}")
            self.running = False
    
    def shutdown(self):
        """Encerra a engine de áudio."""
        self.running = False
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
        except:
            pass
        try:
            self.pa.terminate()
        except:
            pass


# =============================================================================
# INTERFACE GRÁFICA (Tkinter Básico - Estilo Amador)
# =============================================================================
class EqualizerApp(tk.Tk):
    """
    Aplicação principal do Equalizador.
    GUI moderna com tema escuro e visual synthwave.
    """
    
    # Paleta de cores
    COLORS = {
        'bg_dark': '#0a0a0f',
        'bg_mid': '#12121a',
        'bg_light': '#1a1a25',
        'accent_cyan': '#00ffff',
        'accent_magenta': '#ff00ff',
        'accent_pink': '#ff1493',
        'accent_purple': '#9d4edd',
        'text_bright': '#ffffff',
        'text_dim': '#888899',
        'bar_low': '#00ff88',
        'bar_mid': '#ffff00',
        'bar_high': '#ff3366',
        'glow': '#00ffff33',
    }
    
    def __init__(self):
        super().__init__()
        
        # Configuração da janela
        self.title("◈ EQUALIZER ◈")
        self.geometry("900x800")
        self.configure(bg=self.COLORS['bg_dark'])
        self.resizable(True, True)
        self.minsize(800, 700)
        
        # Engine de áudio
        self.audio_engine = AudioEngine()
        self.audio_engine.start()
        
        # Variáveis
        self.slider_vars = [tk.DoubleVar(value=0) for _ in range(5)]
        self.is_playing = False
        self.current_file = None
        
        # Construir interface
        self._build_ui()
        
        # Iniciar atualização do espectro
        self._update_spectrum()
        self._update_progress()
        
        # Bind para fechar corretamente
        self.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        # Carregar arquivo padrão se existir
        self._load_default_file()
    
    def _build_ui(self):
        """Constrói todos os elementos da interface."""
        
        # === Header com título ===
        header = tk.Frame(self, bg=self.COLORS['bg_dark'])
        header.pack(fill="x", pady=(20, 10))
        
        title_label = tk.Label(
            header,
            text="5-BAND EQUALIZER",
            font=("Consolas", 28, "bold"),
            fg=self.COLORS['accent_cyan'],
            bg=self.COLORS['bg_dark']
        )
        title_label.pack()
        
        subtitle = tk.Label(
            header,
            text="━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            font=("Consolas", 10),
            fg=self.COLORS['accent_magenta'],
            bg=self.COLORS['bg_dark']
        )
        subtitle.pack()
        
        # === Área do Analisador de Espectro ===
        self._build_spectrum_analyzer()
        
        # === Área dos Sliders ===
        self._build_equalizer_sliders()
        
        # === Controles de Reprodução ===
        self._build_playback_controls()
        
        # === Barra de Progresso ===
        self._build_progress_bar()
    
    def _build_spectrum_analyzer(self):
        """Constrói o analisador de espectro de 10 bandas."""
        
        # Frame container
        spectrum_container = tk.Frame(self, bg=self.COLORS['bg_dark'])
        spectrum_container.pack(fill="x", padx=30, pady=10)
        
        # Título da seção
        section_label = tk.Label(
            spectrum_container,
            text="◆ SPECTRUM ANALYZER",
            font=("Consolas", 11, "bold"),
            fg=self.COLORS['accent_pink'],
            bg=self.COLORS['bg_dark']
        )
        section_label.pack(anchor="w")
        
        # Frame do analisador com borda
        spectrum_frame = tk.Frame(
            spectrum_container, 
            bg=self.COLORS['bg_mid'],
            highlightbackground=self.COLORS['accent_purple'],
            highlightthickness=2
        )
        spectrum_frame.pack(fill="x", pady=5)
        
        # Canvas para desenhar as barras
        self.spectrum_canvas = tk.Canvas(
            spectrum_frame, 
            height=140, 
            bg=self.COLORS['bg_mid'],
            highlightthickness=0
        )
        self.spectrum_canvas.pack(fill="x", padx=8, pady=8)
        
        # Labels das frequências
        labels_frame = tk.Frame(spectrum_frame, bg=self.COLORS['bg_mid'])
        labels_frame.pack(fill="x", padx=8, pady=(0, 8))
        
        spectrum_freqs = ["31", "62", "125", "250", "500", "1K", "2K", "4K", "8K", "16K"]
        for freq in spectrum_freqs:
            lbl = tk.Label(
                labels_frame, 
                text=freq, 
                font=("Consolas", 8),
                fg=self.COLORS['text_dim'],
                bg=self.COLORS['bg_mid']
            )
            lbl.pack(side="left", expand=True)
        
        # Inicializar barras
        self.spectrum_bars = []
        self.spectrum_heights = [0] * 10
    
    def _build_equalizer_sliders(self):
        """Constrói os 5 sliders verticais do equalizador."""
        
        # Frame container
        eq_container = tk.Frame(self, bg=self.COLORS['bg_dark'])
        eq_container.pack(fill="x", padx=30, pady=10)
        
        # Título da seção
        section_label = tk.Label(
            eq_container,
            text="◆ EQUALIZER BANDS",
            font=("Consolas", 11, "bold"),
            fg=self.COLORS['accent_pink'],
            bg=self.COLORS['bg_dark']
        )
        section_label.pack(anchor="w")
        
        # Frame do EQ com borda
        eq_frame = tk.Frame(
            eq_container, 
            bg=self.COLORS['bg_mid'],
            highlightbackground=self.COLORS['accent_purple'],
            highlightthickness=2
        )
        eq_frame.pack(fill="x", pady=5)
        
        # Container para os sliders
        sliders_frame = tk.Frame(eq_frame, bg=self.COLORS['bg_mid'])
        sliders_frame.pack(pady=15)
        
        self.sliders = []
        self.gain_labels = []
        self.slider_canvases = []
        
        for i, label in enumerate(BAND_LABELS):
            # Frame para cada slider
            slider_frame = tk.Frame(sliders_frame, bg=self.COLORS['bg_mid'])
            slider_frame.pack(side="left", padx=25)
            
            # Label da frequência (colorida)
            freq_colors = ['#00ff88', '#00ffff', '#ffff00', '#ff8800', '#ff3366']
            tk.Label(
                slider_frame, 
                text=label, 
                font=("Consolas", 12, "bold"),
                fg=freq_colors[i],
                bg=self.COLORS['bg_mid']
            ).pack()
            
            # Label +24dB
            tk.Label(
                slider_frame, 
                text="+24", 
                font=("Consolas", 8),
                fg=self.COLORS['text_dim'],
                bg=self.COLORS['bg_mid']
            ).pack()
            
            # Canvas para slider customizado
            slider_canvas = tk.Canvas(
                slider_frame,
                width=40,
                height=150,
                bg=self.COLORS['bg_light'],
                highlightthickness=1,
                highlightbackground=self.COLORS['accent_purple']
            )
            slider_canvas.pack(pady=5)
            self.slider_canvases.append(slider_canvas)
            
            # Slider (escondido, usado apenas para valores)
            slider = tk.Scale(
                slider_frame,
                from_=24,
                to=-60,
                orient="vertical",
                length=150,
                variable=self.slider_vars[i],
                command=lambda val, idx=i: self._on_slider_change(idx, float(val)),
                resolution=1,
                showvalue=False,
                bg=self.COLORS['bg_light'],
                fg=self.COLORS['text_bright'],
                troughcolor=self.COLORS['bg_dark'],
                highlightthickness=0,
                activebackground=self.COLORS['accent_cyan'],
                sliderrelief="flat"
            )
            # Não empacotamos o slider real, usamos o canvas
            slider.pack_forget()
            self.sliders.append(slider)
            
            # Bind do canvas para arrastar
            slider_canvas.bind("<Button-1>", lambda e, idx=i: self._on_canvas_click(e, idx))
            slider_canvas.bind("<B1-Motion>", lambda e, idx=i: self._on_canvas_drag(e, idx))
            
            # Label -60dB
            tk.Label(
                slider_frame, 
                text="-60", 
                font=("Consolas", 8),
                fg=self.COLORS['text_dim'],
                bg=self.COLORS['bg_mid']
            ).pack()
            
            # Label do ganho atual
            gain_label = tk.Label(
                slider_frame, 
                text="0 dB", 
                font=("Consolas", 10, "bold"),
                fg=self.COLORS['accent_cyan'],
                bg=self.COLORS['bg_mid']
            )
            gain_label.pack(pady=3)
            self.gain_labels.append(gain_label)
            
            # Botão de mute estilizado
            mute_btn = tk.Button(
                slider_frame,
                text="MUTE",
                font=("Consolas", 8, "bold"),
                fg=self.COLORS['text_bright'],
                bg=self.COLORS['bg_dark'],
                activeforeground=self.COLORS['accent_magenta'],
                activebackground=self.COLORS['bg_light'],
                relief="flat",
                cursor="hand2",
                command=lambda idx=i: self._mute_band(idx)
            )
            mute_btn.pack(pady=2)
            
            # Desenhar slider inicial
            self._draw_slider(i, 0)
        
        # Botão de Reset estilizado
        reset_btn = tk.Button(
            eq_frame, 
            text="⟲ RESET ALL",
            font=("Consolas", 10, "bold"),
            fg=self.COLORS['bg_dark'],
            bg=self.COLORS['accent_cyan'],
            activeforeground=self.COLORS['bg_dark'],
            activebackground=self.COLORS['accent_magenta'],
            relief="flat",
            cursor="hand2",
            padx=20,
            pady=5,
            command=self._reset_eq
        )
        reset_btn.pack(pady=10)
    
    def _draw_slider(self, index: int, value: float):
        """Desenha o slider customizado no canvas."""
        canvas = self.slider_canvases[index]
        canvas.delete("all")
        
        # Calcular posição (value: -60 a +24 -> y: 145 a 5)
        y_pos = 145 - ((value + 60) / 84) * 140
        
        # Cores do gradiente
        freq_colors = ['#00ff88', '#00ffff', '#ffff00', '#ff8800', '#ff3366']
        color = freq_colors[index]
        
        # Trilha do slider
        canvas.create_rectangle(17, 5, 23, 145, fill=self.COLORS['bg_dark'], outline="")
        
        # Barra preenchida
        canvas.create_rectangle(17, y_pos, 23, 145, fill=color, outline="")
        
        # Linha central (0 dB)
        zero_y = 145 - (60 / 84) * 140  # y para 0 dB
        canvas.create_line(5, zero_y, 35, zero_y, fill=self.COLORS['text_dim'], dash=(2, 2))
        
        # Knob
        canvas.create_oval(
            8, y_pos - 8, 32, y_pos + 8,
            fill=color,
            outline=self.COLORS['text_bright'],
            width=2
        )
    
    def _on_canvas_click(self, event, index: int):
        """Handler para clique no canvas do slider."""
        self._update_slider_from_y(event.y, index)
    
    def _on_canvas_drag(self, event, index: int):
        """Handler para arrastar no canvas do slider."""
        self._update_slider_from_y(event.y, index)
    
    def _update_slider_from_y(self, y: int, index: int):
        """Atualiza o valor do slider baseado na posição Y."""
        # Converter y (5-145) para valor (-60 a +24)
        y = max(5, min(145, y))
        value = 24 - ((y - 5) / 140) * 84
        value = max(-60, min(24, value))
        
        self.slider_vars[index].set(value)
        self._on_slider_change(index, value)
    
    def _build_playback_controls(self):
        """Constrói os controles de reprodução."""
        
        # Frame container
        controls_container = tk.Frame(self, bg=self.COLORS['bg_dark'])
        controls_container.pack(fill="x", padx=30, pady=10)
        
        # Título da seção
        section_label = tk.Label(
            controls_container,
            text="◆ PLAYBACK",
            font=("Consolas", 11, "bold"),
            fg=self.COLORS['accent_pink'],
            bg=self.COLORS['bg_dark']
        )
        section_label.pack(anchor="w")
        
        # Frame dos controles com borda
        controls_frame = tk.Frame(
            controls_container, 
            bg=self.COLORS['bg_mid'],
            highlightbackground=self.COLORS['accent_purple'],
            highlightthickness=2
        )
        controls_frame.pack(fill="x", pady=5)
        
        # Container para os botões
        btn_frame = tk.Frame(controls_frame, bg=self.COLORS['bg_mid'])
        btn_frame.pack(pady=10)
        
        # Estilo comum dos botões
        btn_style = {
            'font': ("Consolas", 11, "bold"),
            'relief': "flat",
            'cursor': "hand2",
            'padx': 15,
            'pady': 8
        }
        
        # Botão Abrir
        self.open_btn = tk.Button(
            btn_frame, 
            text="📁 OPEN",
            fg=self.COLORS['bg_dark'],
            bg=self.COLORS['accent_purple'],
            activeforeground=self.COLORS['bg_dark'],
            activebackground=self.COLORS['accent_pink'],
            command=self._open_file,
            **btn_style
        )
        self.open_btn.pack(side="left", padx=8)
        
        # Botão Play
        self.play_btn = tk.Button(
            btn_frame, 
            text="▶ PLAY",
            fg=self.COLORS['bg_dark'],
            bg=self.COLORS['bar_low'],
            activeforeground=self.COLORS['bg_dark'],
            activebackground=self.COLORS['accent_cyan'],
            command=self._toggle_play,
            **btn_style
        )
        self.play_btn.pack(side="left", padx=8)
        
        # Botão Stop
        self.stop_btn = tk.Button(
            btn_frame, 
            text="⬛ STOP",
            fg=self.COLORS['text_bright'],
            bg=self.COLORS['bar_high'],
            activeforeground=self.COLORS['text_bright'],
            activebackground=self.COLORS['accent_magenta'],
            command=self._stop,
            **btn_style
        )
        self.stop_btn.pack(side="left", padx=8)
        
        # Label do arquivo
        self.file_label = tk.Label(
            controls_frame, 
            text="No file loaded",
            font=("Consolas", 10),
            fg=self.COLORS['text_dim'],
            bg=self.COLORS['bg_mid']
        )
        self.file_label.pack(pady=(0, 10))
    
    def _build_progress_bar(self):
        """Constrói a barra de progresso."""
        
        progress_frame = tk.Frame(self, bg=self.COLORS['bg_dark'])
        progress_frame.pack(fill="x", padx=30, pady=10)
        
        # Container interno
        inner_frame = tk.Frame(
            progress_frame, 
            bg=self.COLORS['bg_mid'],
            highlightbackground=self.COLORS['accent_purple'],
            highlightthickness=2
        )
        inner_frame.pack(fill="x")
        
        time_frame = tk.Frame(inner_frame, bg=self.COLORS['bg_mid'])
        time_frame.pack(fill="x", padx=15, pady=10)
        
        # Labels de tempo
        self.time_current = tk.Label(
            time_frame, 
            text="0:00",
            font=("Consolas", 11, "bold"),
            fg=self.COLORS['accent_cyan'],
            bg=self.COLORS['bg_mid']
        )
        self.time_current.pack(side="left")
        
        self.time_total = tk.Label(
            time_frame, 
            text="0:00",
            font=("Consolas", 11, "bold"),
            fg=self.COLORS['accent_cyan'],
            bg=self.COLORS['bg_mid']
        )
        self.time_total.pack(side="right")
        
        # Canvas para barra de progresso customizada
        self.progress_canvas = tk.Canvas(
            time_frame,
            height=12,
            bg=self.COLORS['bg_dark'],
            highlightthickness=0
        )
        self.progress_canvas.pack(fill="x", expand=True, padx=15)
        
        # Bind para seek
        self.progress_canvas.bind("<Button-1>", self._on_progress_click)
        self.progress_canvas.bind("<B1-Motion>", self._on_progress_click)
        
        self.progress_var = tk.DoubleVar(value=0)
    
    def _on_progress_click(self, event):
        """Handler para clique na barra de progresso."""
        canvas_width = self.progress_canvas.winfo_width()
        if canvas_width > 0:
            position = (event.x / canvas_width) * 100
            position = max(0, min(100, position))
            self.progress_var.set(position)
            self.audio_engine.seek(position / 100)
    
    def _on_slider_change(self, index: int, value: float):
        """Callback quando um slider de EQ muda."""
        # Atualizar visual do slider
        self._draw_slider(index, value)
        
        # Atualizar label
        if value <= -59:
            self.gain_labels[index].config(text="MUTE", fg=self.COLORS['bar_high'])
        else:
            self.gain_labels[index].config(text=f"{value:+.0f} dB", fg=self.COLORS['accent_cyan'])
        
        # Atualizar ganhos na engine
        gains = [var.get() for var in self.slider_vars]
        self.audio_engine.update_gains(gains)
    
    def _mute_band(self, index: int):
        """Silencia uma banda."""
        self.slider_vars[index].set(-60)
        self._draw_slider(index, -60)
        self.gain_labels[index].config(text="MUTE", fg=self.COLORS['bar_high'])
        
        gains = [var.get() for var in self.slider_vars]
        self.audio_engine.update_gains(gains)
    
    def _reset_eq(self):
        """Reseta todos os sliders para 0 dB."""
        for i, var in enumerate(self.slider_vars):
            var.set(0)
            self._draw_slider(i, 0)
            self.gain_labels[i].config(text="0 dB", fg=self.COLORS['accent_cyan'])
        
        self.audio_engine.update_gains([0, 0, 0, 0, 0])
    
    def _open_file(self):
        """Abre diálogo para selecionar arquivo de áudio."""
        filetypes = [
            ("Audio Files", "*.mp3 *.wav *.flac *.ogg"),
            ("MP3", "*.mp3"),
            ("WAV", "*.wav"),
            ("All files", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(filetypes=filetypes)
        
        if filepath:
            self.file_label.config(text="Loading...", fg=self.COLORS['accent_cyan'])
            self.update()
            
            if self.audio_engine.load_audio(filepath):
                filename = filepath.split("/")[-1].split("\\")[-1]
                # Truncar nome se muito longo
                if len(filename) > 50:
                    filename = filename[:47] + "..."
                self.file_label.config(text=f"♫ {filename}", fg=self.COLORS['bar_low'])
                self.current_file = filepath
                
                duration = self.audio_engine.get_duration()
                self.time_total.config(text=self._format_time(duration))
            else:
                messagebox.showerror("⚠ Error", "Could not load the audio file.")
                self.file_label.config(text="Error loading file", fg=self.COLORS['bar_high'])
    
    def _toggle_play(self):
        """Alterna entre play e pause."""
        if self.audio_engine.audio_data is None:
            messagebox.showwarning("⚠ Warning", "Load an audio file first!")
            return
        
        if self.is_playing:
            self.audio_engine.pause()
            self.play_btn.config(text="▶ PLAY", bg=self.COLORS['bar_low'])
        else:
            self.audio_engine.play()
            self.play_btn.config(text="⏸ PAUSE", bg=self.COLORS['bar_mid'])
        
        self.is_playing = not self.is_playing
    
    def _stop(self):
        """Para a reprodução."""
        self.audio_engine.stop()
        self.is_playing = False
        self.play_btn.config(text="▶ PLAY", bg=self.COLORS['bar_low'])
        self.progress_var.set(0)
        self.time_current.config(text="0:00")
    
    def _update_spectrum(self):
        """Atualiza o analisador de espectro com visual moderno."""
        spectrum = self.audio_engine.get_spectrum_data()
        
        # Limpar canvas
        self.spectrum_canvas.delete("all")
        
        # Desenhar barras
        canvas_width = self.spectrum_canvas.winfo_width()
        canvas_height = 130
        bar_width = canvas_width / 12
        
        # Cores gradiente para cada barra (verde -> amarelo -> vermelho)
        bar_colors = [
            '#00ff88', '#00ff66', '#44ff44', '#88ff00', '#ccff00',
            '#ffff00', '#ffcc00', '#ff8800', '#ff4400', '#ff0044'
        ]
        
        for i, magnitude in enumerate(spectrum):
            adjusted = magnitude ** 0.7
            height = int(adjusted * 120)
            height = max(3, height)  # Altura mínima
            
            x1 = bar_width + i * bar_width + 3
            x2 = x1 + bar_width * 0.75
            y1 = canvas_height
            y2 = canvas_height - height
            
            # Cor baseada na intensidade e posição
            if adjusted > 0.8:
                color = self.COLORS['bar_high']
            elif adjusted > 0.5:
                color = self.COLORS['bar_mid']
            else:
                color = bar_colors[i]
            
            # Glow effect (borda externa)
            self.spectrum_canvas.create_rectangle(
                x1 - 2, y2 - 3, x2 + 2, y1,
                fill='',
                outline=color,
                width=1,
                tags="glow"
            )
            
            # Barra principal
            self.spectrum_canvas.create_rectangle(
                x1, y1, x2, y2,
                fill=color,
                outline='',
                tags="bars"
            )
            
            # Highlight no topo
            if height > 10:
                self.spectrum_canvas.create_rectangle(
                    x1, y2, x2, y2 + 3,
                    fill='#ffffff',
                    outline='',
                    tags="highlight"
                )
        
        # Linhas de referência horizontais
        for db_line in [0.25, 0.5, 0.75]:
            y = canvas_height - (db_line * 120)
            self.spectrum_canvas.create_line(
                0, y, canvas_width, y,
                fill='#444455',
                dash=(2, 4),
                tags="grid"
            )
        
        # Reagendar
        self.after(40, self._update_spectrum)
    
    def _update_progress(self):
        """Atualiza a barra de progresso."""
        # Desenhar barra de progresso
        self._draw_progress_bar()
        
        if self.is_playing:
            position = self.audio_engine.get_position() * 100
            current_time = self.audio_engine.get_current_time()
            
            self.progress_var.set(position)
            self.time_current.config(text=self._format_time(current_time))
            
            if position >= 99.9:
                self._stop()
        
        self.after(100, self._update_progress)
    
    def _draw_progress_bar(self):
        """Desenha a barra de progresso customizada."""
        canvas = self.progress_canvas
        canvas.delete("all")
        
        width = canvas.winfo_width()
        height = 12
        progress = self.progress_var.get() / 100
        
        # Background
        canvas.create_rectangle(0, 2, width, height - 2, fill=self.COLORS['bg_light'], outline='')
        
        # Progresso preenchido com gradiente
        fill_width = int(width * progress)
        if fill_width > 0:
            # Gradiente simulado
            canvas.create_rectangle(
                0, 2, fill_width, height - 2,
                fill=self.COLORS['accent_cyan'],
                outline=''
            )
            
            # Brilho no topo
            canvas.create_rectangle(
                0, 2, fill_width, 4,
                fill='#88ffff',
                outline=''
            )
        
        # Marcador de posição
        if fill_width > 0:
            canvas.create_oval(
                fill_width - 5, 0, fill_width + 5, height,
                fill=self.COLORS['accent_cyan'],
                outline=self.COLORS['text_bright'],
                width=1
            )
    
    def _format_time(self, seconds: float) -> str:
        """Formata segundos em M:SS."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"
    
    def _load_default_file(self):
        """Carrega o arquivo MP3 padrão da pasta do projeto."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_file = os.path.join(script_dir, "Save a Prayer [NCoxQna0JNo].mp3")
        
        if os.path.exists(default_file):
            self.file_label.config(text="Loading...", fg=self.COLORS['accent_cyan'])
            self.update()
            
            if self.audio_engine.load_audio(default_file):
                filename = os.path.basename(default_file)
                if len(filename) > 50:
                    filename = filename[:47] + "..."
                self.file_label.config(text=f"♫ {filename}", fg=self.COLORS['bar_low'])
                self.current_file = default_file
                
                duration = self.audio_engine.get_duration()
                self.time_total.config(text=self._format_time(duration))
    
    def _on_closing(self):
        """Callback ao fechar a janela."""
        self.audio_engine.shutdown()
        self.destroy()


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================
if __name__ == "__main__":
    # Pré-compilar funções JIT (evita delay no primeiro play)
    warmup_jit()
    
    app = EqualizerApp()
    app.mainloop()
