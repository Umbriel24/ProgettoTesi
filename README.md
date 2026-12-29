# Cosa succede a una rete neurale quando mancano i dati?

Questa repo raccoglie il codice e il testo della mia tesi di laurea in Ingegneria Informatica
all'Università Guglielmo Marconi: *Robustezza di classificatori neurali in condizioni di
informazione incompleta: riduzione dei campioni, rimozione di classi e recupero few-shot*.

Se preferisci andare dritto al punto, [qui trovi la tesi in PDF](tesi/main.pdf).

## Perché esiste questa repo

Di solito un classificatore di immagini si addestra e si valuta su dataset ordinati, in cui ogni
classe ha i suoi esempi. Fuori dai benchmark è raro che vada così: di alcune categorie si hanno
poche foto, di altre nessuna, e spesso ci si accorge che ne manca una quando il modello è già in
uso.

Avere *poche immagini* e non avere *una classe intera* sono però due problemi diversi, anche se
in entrambi i casi diciamo che "mancano i dati". La tesi nasce dalla voglia di separarli e
misurarli uno alla volta, a parità di immagini tolte.

All'inizio codice e testo vivevano in due repo distinte, cresciute in fretta tra un esperimento e
l'altro. Le ho riunite e ho riscritto il codice, perché chi legge la tesi possa anche vedere come
funziona e, volendo, rifare gli esperimenti.

## Cosa volevamo dimostrare

Siamo partiti da tre domande:

1. **Quanto pesa avere meno esempi per ogni classe?** Nella tesi lo chiamiamo *macro-drop*: tutte
   le classi restano, ma con meno immagini.
2. **Quanto pesa perdere intere classi?** È il *micro-drop*: alcune razze spariscono del tutto dal
   training, e il modello se le trova davanti soltanto durante il test.
3. **Le classi perse si possono recuperare senza riaddestrare la rete?** Cioè: quello che il
   modello ha imparato dalle altre classi basta per riconoscerne una nuova da cinque foto?

### Cosa abbiamo trovato

Su Oxford-IIIT Pet, il dataset con cani e gatti di 37 razze, togliere un po' di immagini a
ciascuna razza non ha prodotto un peggioramento riconoscibile. Togliere razze intere invece sì, e
il modello è peggiorato **anche su quelle che aveva visto**. In parte è inevitabile: davanti a una
razza sconosciuta deve comunque rispondere con una di quelle che conosce, e sbaglia.

![F1 sulle classi note al crescere del micro-drop, Oxford-IIIT Pet](docs/figures/micro_dropout_f1.png)

Non tutte le reti reagiscono allo stesso modo. EfficientNet è rimasta la migliore a ogni livello,
mentre ResNet18 è quella che ha sofferto di più. Questi sono gli F1-score sulle razze note, come
media e deviazione standard su due seed:

| Rete | Dati completi | Micro-drop 20% | Micro-drop 40% |
|---|---|---|---|
| EfficientNet | 0.849 ± 0.028 | 0.811 ± 0.002 | 0.745 ± 0.003 |
| ResNet50 | 0.816 ± 0.018 | 0.670 ± 0.004 | 0.688 ± 0.018 |
| DenseNet | 0.779 ± 0.018 | 0.744 ± 0.025 | 0.702 ± 0.017 |
| ResNet18 | 0.716 ± 0.024 | 0.670 ± 0.024 | 0.561 ± 0.009 |

Quanto al recupero, con cinque foto per razza il modello ha riconosciuto tra il 36% e il 53% delle
immagini di razze mai viste, a seconda della rete, nei tre livelli di drop riportati in tabella nella
tesi (5, 20 e 40%). Non è un sostituto dell'addestramento, e di solito costa qualcosa sulle razze già
note, da 1 a 13 punti. Ma senza quel passaggio il modello non avrebbe modo di riconoscerle.

Le altre tabelle sono in [`results/thesis`](results/thesis). Come sono stati ottenuti
è spiegato [più sotto](#una-nota-sui-numeri).

## Come lo abbiamo fatto

**Abbiamo scelto due dataset con una gerarchia.** In Oxford-IIIT Pet ogni immagine ha una razza e
una specie; in CIFAR-100 una classe e una superclasse. Il primo ha foto nitide e poche classi, il
secondo immagini minuscole e cento classi.

**Abbiamo addestrato reti che rispondono a due domande insieme.** Partono dai pesi di ImageNet e
hanno due uscite: una dice la razza, l'altra la specie. Le architetture sono ResNet18, ResNet50,
DenseNet ed EfficientNet-B0; su CIFAR-100, per ragioni di tempo, solo ResNet50 ed EfficientNet.

**Abbiamo rovinato i dati di proposito, un passo alla volta.** Dal training set abbiamo tolto dal 5
al 40% delle immagini, ripetendo ogni volta l'addestramento. Validazione e test non sono mai stati
toccati, così tutti i modelli affrontano lo stesso esame.

**Abbiamo tenuto separati due voti.** Uno su tutte le classi, che dice quanto ci si può fidare del
modello nel mondo reale; l'altro solo su quelle viste in training, che dice quanto bene ha imparato
ciò che gli è stato mostrato.

**Infine abbiamo provato a recuperare le classi perse.** La rete resta congelata e la usiamo solo
per trasformare le immagini in vettori. Ogni classe diventa il punto medio dei suoi esempi, il
*prototipo*, e una nuova immagine prende la classe del prototipo più vicino. L'idea viene dalle
[reti prototipiche](https://arxiv.org/abs/1703.05175) di Snell et al.

Il perché delle singole scelte è raccontato in [`docs/design.md`](docs/design.md).

## Una nota sui numeri

I risultati riportati qui sono quelli pubblicati nella tesi, ottenuti eseguendo gli esperimenti su
Kaggle e Lightning AI. Il codice di questa repo ne è una versione riordinata, che segue la
metodologia descritta nel capitolo 3. Gli addestramenti non sono stati ripetuti dopo il riordino:
rilanciandoli, i valori possono differire da quelli in tabella.

Gli esperimenti usano due seed per Oxford-IIIT Pet e uno per CIFAR-100. Limiti e possibili sviluppi
sono discussi nel capitolo 6 della tesi.

## Provarlo

### Con Python

Serve Python 3.11 o successivo. Se hai una GPU, installa prima la
[versione di PyTorch giusta](https://pytorch.org/get-started/locally/) per la tua scheda.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Per farsi un'idea basta una rete sola, con e senza micro-drop:

```bash
dropstudy download   --dataset pets
dropstudy train      --dataset pets --backbones resnet18 --drop-types micro --percentages 0 20 --seeds 777
dropstudy evaluate   --dataset pets
dropstudy prototypes --dataset pets
dropstudy plot       --dataset pets
```

Senza opzioni, `train` esegue tutta la griglia della tesi: 136 addestramenti per Pet, 34 con
`--dataset cifar100`. Se lo interrompi, riparte dal primo modello mancante. Modelli, report e
grafici finiscono in `outputs/`.

I test si lanciano con `pytest` e non hanno bisogno di scaricare nulla.

### Con Docker

Se preferisci non installare nulla, c'è un'immagine già configurata. Per controllare che funzioni
bastano i test, che non scaricano i dataset:

```bash
docker compose run --rm test
```

I comandi sono gli stessi di prima, preceduti da `docker compose run --rm dropstudy`:

```bash
mkdir -p data outputs
docker compose run --rm dropstudy download --dataset pets
docker compose run --rm dropstudy train    --dataset pets --backbones resnet18 --drop-types micro --percentages 0 20 --seeds 777 --epochs 1
docker compose run --rm dropstudy evaluate --dataset pets
```

Dataset e risultati restano nelle cartelle `data/` e `outputs/`, fuori dal container; servono circa
2 GB liberi per i dati e 1,5 GB per l'immagine. L'esempio si ferma a un'epoca perché l'immagine usa la
CPU: basta per vedere il percorso completo, non per ottenere risultati confrontabili con la tesi. Per
l'intera griglia serve una GPU. Con una NVIDIA e il
[Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installato, aggiungi il secondo file di configurazione:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml run --rm dropstudy train --dataset pets
```

## Dove trovare le cose

| | |
|---|---|
| [`src/dropstudy`](src/dropstudy) | il codice: dati, modelli, addestramento, valutazione, prototipi |
| [`tests`](tests) | i test, su piccoli dataset sintetici |
| [`results/thesis`](results/thesis) | le tabelle della tesi in CSV |
| [`docs`](docs/design.md) | le scelte progettuali |
| [`tesi`](tesi) | i sorgenti LaTeX e il PDF |

Il codice è distribuito con licenza [MIT](LICENSE).

*Umberto Gargiulo*
