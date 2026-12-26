"""Turns the splitter's 53 instrument guesses into the layers a person would name."""

FAMILIES = {
    'Guitar': ['acoustic-guitar', 'electric-guitar', 'banjo', 'dobro', 'mandolin', 'ukulele', 'sitar', 'strings'],
    'Keys': ['keys', 'piano', 'digital-piano', 'organ', 'harpsichord', 'accordion'],
    'Synth': ['synth'],
    'Strings': ['bowed_strings', 'violin', 'viola', 'cello'],
    'Wind': ['wind', 'woodwind', 'brass', 'saxophone', 'flute', 'clarinet', 'oboe', 'bassoon', 'trumpet', 'trombone',
             'french-horn', 'tuba', 'harmonica'],
    'Bells': ['bells', 'glockenspiel', 'marimba', 'wind-chimes', 'harp'],
}
# how dependable each guess is (published separation scores of the model, turned into a weight)
SDR = {'acoustic-guitar': 5.0, 'electric-guitar': 8.2, 'banjo': 3.2, 'dobro': 7.7, 'mandolin': 4.4, 'ukulele': 6.8, 'sitar': 4.7,
       'keys': 9.3, 'piano': 6.8, 'digital-piano': 8.0, 'organ': 10.4, 'harpsichord': 1.6, 'accordion': 6.2, 'synth': 2.1,
       'bowed_strings': 12.4, 'strings': 8.8, 'violin': 3.1, 'viola': 1.9, 'cello': 5.0, 'harp': 6.4, 'wind': 8.6, 'woodwind': 3.3,
       'brass': 6.7, 'saxophone': 8.9, 'flute': 6.2, 'clarinet': 5.1, 'oboe': 3.4, 'bassoon': 4.7, 'trumpet': 5.0, 'trombone': 2.7,
       'french-horn': 5.3, 'tuba': 7.2, 'harmonica': 10.9, 'bells': 1.1, 'glockenspiel': 3.7, 'marimba': 4.5, 'wind-chimes': 4.6}
WANTED = sorted(SDR)
trust = lambda n: 1 / (1 + 10 ** (-(SDR[n] - 4.0) / 5.0))
