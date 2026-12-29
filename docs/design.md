# Scelte progettuali

## Due forme di scarsità a confronto

| | Macro-drop | Micro-drop |
|---|---|---|
| Cosa simula | pochi dati per classe | classi mai raccolte |
| Cosa rimuove | la stessa quota da ogni classe | classi intere, una alla volta |
| Classi nel training | tutte | solo una parte |

Entrambi operano sul numero di immagini, non sul numero di classi. Nel micro-drop l'ultima classe
estratta può quindi essere rimossa solo in parte: il modello la vede e resta tra quelle note.

Su Oxford-IIIT Pet il micro-drop riguarda solo le 25 razze di cani. Le razze di gatti sono 12: una
selezione su tutte potrebbe colpire quasi solo loro, alterando l'equilibrio tra le due specie.

## Validazione e test sempre integri

La degradazione tocca solo il training set. Le head hanno sempre un'uscita per ogni classe del
dataset, così il modello viene valutato anche su classi mai viste: le sbaglia, e l'errore si misura.

## Due letture dell'F1

- **F1 globale**: su tutte le classi. Quanto è affidabile il modello nel mondo reale?
- **F1 classi note**: solo sulle classi viste in training. Quanto bene ha imparato ciò che ha visto?

La seconda non è del tutto indipendente dalle classi rimosse: le loro immagini vengono per forza
assegnate a classi note, come falsi positivi.

## Un solo punto per ricostruire i dati

`load_experiment_data(config)` è l'unica funzione che produce split e degradazione. Training,
valutazione e prototipi la chiamano con la configurazione salvata nel checkpoint, quindi vedono
sempre le stesse classi rimosse. Il seed del support set è separato e non influisce sui dati.

## Prototipi

Il modello resta congelato. Il prototipo di una classe è la media degli embedding, cioè delle
feature prima delle head: tutto il training set per le classi note, 5 immagini per quelle rimosse.
Un'immagine di test prende la classe del prototipo più vicino in distanza euclidea.
