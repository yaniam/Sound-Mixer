# Equalizador de 5 Bandas

Um equalizador de áudio em tempo real feito em Python puro, com processamento digital de sinais implementado "na mão" usando Numba JIT para performance.

![Interface do Equalizador](equalizer.png)

## Por que esse projeto?

Esse projeto nasceu da vontade de entender como funciona um equalizador de verdade, não usando bibliotecas prontas, mas implementando as equações do livro-texto. Cada função matemática (FFT, convolução, sinc, janelas) foi escrita manualmente com Numba para otimização.

## O que ele faz

- Carrega arquivos de áudio (MP3, WAV, FLAC, etc.)
- Aplica equalização em 5 bandas de frequência em tempo real
- Mostra um analisador de espectro de 10 bandas
- Tudo processado em thread separada pra não travar a interface

## As 5 bandas

| Banda | Centro | Descrição |
|-------|--------|-----------|
| 100 Hz | Graves profundos | Bumbo, sub-baixo |
| 330 Hz | Graves médios | Corpo do baixo, calor |
| 1 kHz | Médios | Vocais, presença |
| 3.3 kHz | Médios-agudos | Clareza, ataque |
| 10 kHz | Agudos | Brilho, ar |

O range vai de -60 dB (mudo) até +24 dB de boost.

## Instalação

Você vai precisar do Python 3.8+ e do FFmpeg instalado no sistema.

```bash
pip install numpy pyaudio pydub numba
```

Para o FFmpeg:
- **Windows**: Baixe de ffmpeg.org e adicione ao PATH
- **Linux**: `sudo apt install ffmpeg`
- **macOS**: `brew install ffmpeg`

## Como usar

```bash
python equalizer_mono.py
```

1. O programa já tenta carregar um arquivo padrão se existir
2. Ou clique em OPEN para escolher uma música
3. Aperte PLAY
4. Mexa nos sliders e veja o espectro reagindo

## Como funciona por dentro

### Filtros FIR com Método da Janela

Cada banda usa um filtro passa-faixa criado assim:

1. Calcula a resposta ao impulso ideal (função sinc)
2. Trunca pra um número finito de coeficientes (201 taps)
3. Aplica janela de Hamming pra suavizar

A fórmula do filtro passa-faixa é:

```
h[n] = 2*fc_high*sinc(2*fc_high*(n-M/2)) - 2*fc_low*sinc(2*fc_low*(n-M/2))
```

Onde `sinc(x) = sin(πx) / (πx)`.

### Convolução via FFT

Em vez de fazer convolução no tempo (O(N*M)), usamos o teorema da convolução:

```
y = IFFT(FFT(x) * FFT(h))
```

Isso é muito mais rápido pra filtros longos.

### Overlap-Add

Pra processar em tempo real sem clicks entre os blocos, uso overlap-add. Cada chunk de 2048 amostras é convoluído, e as caudas são somadas com o próximo bloco.

### Analisador de Espectro

O espectro é calculado com FFT de 8192 pontos (juntando 4 chunks). A energia de cada banda é calculada somando as magnitudes dentro da faixa de frequência correspondente.

## Estrutura do código

```
equalizer_mono.py
├── Funções JIT (Numba)
│   ├── sinc(), sinc_array()      # Função sinc manual
│   ├── hamming_window()          # Janela de Hamming
│   ├── fft(), ifft()             # FFT/IFFT Cooley-Tukey
│   ├── fft_convolve()            # Convolução via FFT
│   └── rms()                     # Cálculo de RMS
│
├── Processamento de Filtros
│   ├── sinc_bandpass_filter()    # Cria filtro passa-faixa
│   ├── create_base_filters()     # 5 filtros base
│   └── combine_filters()         # Combina com ganhos
│
├── AudioEngine (Thread)
│   ├── load_audio()              # Carrega com pydub
│   ├── _process_chunk()          # Aplica filtro + overlap-add
│   ├── _audio_callback()         # Callback do PyAudio
│   └── get_spectrum_data()       # FFT pro analisador
│
└── EqualizerApp (GUI Tkinter)
    ├── Spectrum Analyzer         # 10 barras coloridas
    ├── EQ Sliders                # 5 controles verticais
    └── Playback Controls         # Play, Stop, Seek
```

## Detalhes técnicos

- **Sample rate**: 44100 Hz
- **Chunk size**: 2048 amostras (~46ms)
- **Filtro**: 201 coeficientes (M)
- **FFT do espectro**: 8192 pontos
- **Processamento**: Mono (convertido de stereo se necessário)

## Performance

O warmup do Numba JIT acontece na inicialização, então a primeira execução demora uns segundos. Depois disso, roda suave em tempo real.

---

Projeto acadêmico de Processamento Digital de Sinais.
