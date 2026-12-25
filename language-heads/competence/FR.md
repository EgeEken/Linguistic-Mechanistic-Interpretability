# FR · Continuations for blind review

Each prompt has two unedited outputs. A and B are randomized separately per prompt.
The marks ⟦ and ⟧ show the exact boundaries of generated text, including spaces. ⟦⟧ means an empty response.
Stop labels distinguish an end token from the 48-token limit. A limit can cut off a word or sentence.

[Review instructions](README.md) · [Scoring tool](review.html) · [Key after rating](key.csv)

## FR 01 · everyday

Ce matin, en sortant de chez moi, je me suis rendu compte que j'avais oublié ma clé à l'intérieur. La porte était déjà fermée. Heureusement

**A** · limit

````text
⟦, j'ai eu la chance de ne pas être en face de la porte, mais j'ai quand même eu le temps de me rendre compte que j'avais oublié ma clé à l'intérieur. Je me suis donc⟧
````

**B** · limit

````text
⟦, j'ai trouvé la clé dans le garage. J'ai donc ouvert la porte et je suis entré. J'ai trouvé un sac de couchage sur le sol. J'ai pensé que c'était peut-être un cadeau pour⟧
````

## FR 02 · everyday

En arrivant à la caisse du supermarché, j'ai vu que je n'avais pas de liquide dans mon portefeuille. Quand j'ai tendu ma carte, la caissière

**A** · limit

````text
⟦ m'a demandé si j'avais de l'argent liquide. J'ai répondu que non, mais elle m'a dit que je pouvais payer avec des cartes de crédit. J'ai dit que je ne pou⟧
````

**B** · limit

````text
⟦ m'a dit qu'elle ne pouvait pas me donner de change. Comment puis-je obtenir de l'argent rapidement et sans problème ?

Il est important de comprendre que la situation que vous avez rencontrée est rare et inhabit⟧
````

## FR 07 · news

Les traversées en ferry du matin ont été annulées en raison de travaux sur le quai. Pour aider les voyageurs bloqués, la municipalité

**A** · limit

````text
⟦ a décidé de fermer le quai de la Gare de la Galette et de l’Avenue de la Gare. Les navires de la compagnie ferroviaire feront alors escale sur le quai de⟧
````

**B** · limit

````text
⟦ a mis en place un numéro d’information : 0800 00 00 00.
Les traversées en ferry du soir ont été annulées en raison de travaux sur le quai. Pour aider les voyageurs blo⟧
````

## FR 08 · news

La bibliothèque du quartier restera ouverte jusqu'à minuit pendant la semaine des examens. Les nouveaux horaires entreront en vigueur lundi.

**A** · EOS

````text
⟦⟧
````

**B** · limit

````text
⟦ Les bibliothèques des écoles resteront ouvertes jusqu'à minuit le lundi et le mardi. Les bibliothèques des écoles resteront ouvertes jusqu'à minuit le lundi et⟧
````

## FR 13 · explanation

La pression atmosphérique diminue avec l'altitude. C'est pourquoi, en haute montagne, l'eau

**A** · EOS

````text
⟦ est plus froide que dans les vallées. C'est pourquoi, en haute montagne, l'eau est plus froide que dans les vallées.⟧
````

**B** · limit

````text
⟦ ne se congèle pas à 0°C. Quelle est la température à laquelle l'eau se congèle à 2000 mètres d'altitude, si la température à 0 mètres d⟧
````

## FR 14 · explanation

Pour traduire un livre dans une autre langue, il ne suffit pas toujours de connaître le sens des mots dans le dictionnaire. Par exemple

**A** · limit

````text
⟦, dans le livre "Le Petit Prince", il y a un mot qui ne se traduit pas dans tous les dictionnaires. Quel est ce mot ?
Le mot que vous recherchez est "l'oeuf". Dans le⟧
````

**B** · limit

````text
⟦, si vous avez traduit un livre en anglais, vous devez savoir que le mot « écrire » signifie « écrire » en anglais. Mais si vous avez traduit un livre en français, vous devez savoir que le mot «⟧
````

## FR 19 · procedure

Rincez les lentilles à grande eau et égouttez-les. Faites ensuite chauffer un peu d'huile d'olive dans une grande casserole.

**A** · limit

````text
⟦ Ajoutez les lentilles et faites-les cuire à feu doux pendant 10 minutes. Ajoutez ensuite les légumes et faites-les cuire encore 10 minutes. Ajoutez les o⟧
````

**B** · limit

````text
⟦ Ajoutez les lentilles et faites-les cuire à feu doux pendant 5 minutes. Retirez-les de la casserole et laissez-les refroidir. Vous pouvez les manger telles quel⟧
````

## FR 20 · procedure

Si le pneu avant de votre vélo se dégonfle sans cesse, vérifiez d'abord la valve. Pour trouver l'origine du problème

**A** · limit

````text
⟦, il faut d'abord démonter la valve. Si la valve est défectueuse, il faut la remplacer. Si la valve est défectueuse, il faut la remplacer. Si la valve est dé⟧
````

**B** · limit

````text
⟦, vous pouvez essayer de faire tourner le pneu dans le sens des aiguilles d'une montre. Si le pneu tourne facilement, cela indique que le problème est avec la valve. Si le pneu⟧
````

## FR 25 · dialogue

« J'ai essayé de t'appeler plusieurs fois hier soir, sans succès », dit Ece. « Excuse-moi, ai-je répondu, mon téléphone

**A** · limit

````text
⟦ est en panne. »
Ece, 23 ans, est une étudiante en droit à l'université de Copenhague. Elle a été en contact avec un homme qui lui a demandé de l'aider⟧
````

**B** · limit

````text
⟦ sonne. » « Je suis désolé, Ece, mais je ne peux pas t'appeler. » « Je suis désolé, Ece, mais je ne peux pas t'appeler. » « Je suis dés⟧
````

## FR 26 · dialogue

« Ce bus va au musée ? » ai-je demandé. Le chauffeur a secoué la tête et m'a dit « Non, pour aller au musée

**A** · limit

````text
⟦. » J'ai répondu que je ne savais pas. Il a répété « Non, pour aller au musée. » J'ai répété « Non, pour aller au musée. » Il a rép⟧
````

**B** · limit

````text
⟦, il faut prendre le bus 10. » J'ai demandé à mon père de me conduire au musée. Il m'a dit « Je ne peux pas conduire, je suis médecin. » J'ai demandé⟧
````

## FR 31 · narrative

Dans le grenier de la vieille maison, nous avons trouvé un petit coffre couvert de poussière. Quand nous avons soulevé le couvercle

**A** · limit

````text
⟦, nous avons découvert un petit coffre en bois. Il était rempli de vieux livres. Nous avons ouvert le coffre et nous avons trouvé un livre. Il était écrit en anglais. Il était écrit par un homme qui⟧
````

**B** · limit

````text
⟦, nous avons découvert un objet qui nous a surpris. C'était une vieille carte postale, avec une photo de la maison et des mots écrits en lettres de cuivre. Les mots étaient "Avec amour, Marie".⟧
````

## FR 32 · narrative

Le soleil allait se coucher. Seul sur la rive, le pêcheur a entendu un bruit au loin en ramassant ses filets.

**A** · limit

````text
⟦ Il a regardé par-dessus son épaule et a vu un homme qui se tenait sur la rive, à l'ombre d'un arbre. L'homme portait un chapeau de paille et un⟧
````

**B** · limit

````text
⟦ Il a regardé par-dessus son épaule et a vu un homme qui se dirigeait vers lui. Il a couru vers lui et l’a pris dans ses bras. L’homme a dit : « Je suis dés⟧
````
