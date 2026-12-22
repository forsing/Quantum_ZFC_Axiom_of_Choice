# Quantum_ZFC_Axiom_of_Choice 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum ZFC Axiom of Choice V1
Quantum Choice Functions
Coherent Subset Completion
Set Intersection Normalization
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Matematicka adaptacija funkcije izbora
nad porodicama konacnih skupova.

741 kvantna memorija parova.
9139 neuredjenih trojki.
105 amplituda izbora po sedmorki.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.
"""


import random
import math
import itertools

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import HamiltonianGate


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

QUBITS = 6
DIM = 1 << QUBITS

AVAILABLE = N - 2
POSITIVE = K - 2
NEGATIVE = AVAILABLE - POSITIVE

MAX_RUN = 4

PAIR_COUNT = math.comb(N, 2)
TRIPLE_COUNT = math.comb(N, 3)

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

MAP_BATCH = 32768


# ================================================================
# PARAMETRI KVANTNOG UCENJA
# ================================================================

@dataclass(frozen=True)
class ChoiceParameters:

    angle: float
    decay: float


DECAY_VALUES = (
    0.0,
    0.5,
)

ANGLE_VALUES = (
    -0.045,
    -0.015,
    -0.005,
    0.005,
    0.015,
    0.045,
)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class CombinatorialSpace:

    pairs: np.ndarray
    triples: np.ndarray
    pair_index: np.ndarray
    triple_index: np.ndarray

    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_c: np.ndarray

    choice_a: np.ndarray
    choice_b: np.ndarray
    choice_c: np.ndarray


@dataclass
class HistoryRecord:

    pair_ids: np.ndarray
    permutation: np.ndarray
    observed_triples: np.ndarray


@dataclass
class Distribution:

    triple_amplitudes: np.ndarray
    normalizer: float
    memory_norm_error: float


@dataclass
class Prediction:

    combination: tuple
    probability: float
    amplitude: float
    checked: int
    enumerated_mass: float


@dataclass
class Result:

    path: Path
    parameters: ChoiceParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: Distribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def real_array(values, name):

    values = np.asarray(values)

    if np.iscomplexobj(values):

        require(
            np.max(
                np.abs(values.imag)
            ) < 1.0e-9,
            f"{name}: neocekivan imaginarni deo."
        )

        values = values.real

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    require(
        np.all(
            np.isfinite(values)
        ),
        f"{name}: neispravne numericke vrednosti."
    )

    return values


def normalize_vector(vector):

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    norm = float(
        np.linalg.norm(vector)
    )

    require(
        np.isfinite(norm)
        and norm > EPS,
        "Neispravna norma vektora."
    )

    return vector / norm


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT ima duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "NEXT je van opsega 1-39."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


# ================================================================
# KOMBINATORNI PROSTOR SKUPOVA
# ================================================================

"""
Osnovni skup:

X = {1, ..., 39}

Porodica neuredjenih parova:

P2(X)

Porodica neuredjenih trojki:

P3(X)

Za svaki par A = {i,j} postoji kvantna memorija
mogucih izbora iz skupa:

X \\ A

Broj aktivnih amplituda:

39 - 2 = 37

Svaki par ima sopstveno kvantno stanje.
"""


def build_space(size=N):

    pairs = np.asarray(
        list(
            itertools.combinations(
                range(size),
                2,
            )
        ),
        dtype=np.int32,
    )

    triples = np.asarray(
        list(
            itertools.combinations(
                range(size),
                3,
            )
        ),
        dtype=np.int32,
    )

    pair_index = np.full(
        (size, size),
        -1,
        dtype=np.int32,
    )

    pair_ids = np.arange(
        len(pairs),
        dtype=np.int32,
    )

    pair_index[
        pairs[:, 0],
        pairs[:, 1],
    ] = pair_ids

    pair_index[
        pairs[:, 1],
        pairs[:, 0],
    ] = pair_ids

    triple_index = np.full(
        (size, size, size),
        -1,
        dtype=np.int32,
    )

    triple_ids = np.arange(
        len(triples),
        dtype=np.int32,
    )

    for permutation in itertools.permutations(
        range(3)
    ):

        triple_index[
            triples[:, permutation[0]],
            triples[:, permutation[1]],
            triples[:, permutation[2]],
        ] = triple_ids

    a = triples[:, 0]
    b = triples[:, 1]
    c = triples[:, 2]

    return CombinatorialSpace(
        pairs=pairs,
        triples=triples,
        pair_index=pair_index,
        triple_index=triple_index,

        pair_a=pair_index[b, c],
        pair_b=pair_index[a, c],
        pair_c=pair_index[a, b],

        choice_a=a,
        choice_b=b,
        choice_c=c,
    )


SPACE = build_space()


# ================================================================
# POZICIJE PODSKUPOVA UNUTAR SEDMORKE
# ================================================================

PAIR_POSITIONS = np.asarray(
    list(
        itertools.combinations(
            range(K),
            2,
        )
    ),
    dtype=np.int32,
)

TRIPLE_POSITIONS = np.asarray(
    list(
        itertools.combinations(
            range(K),
            3,
        )
    ),
    dtype=np.int32,
)


# ================================================================
# PRIPREMA ISTORIJSKIH SKUPOVA
# ================================================================

"""
Jedno kolo sadrzi 21 neuredjeni par.

Za svaki par:

5 brojeva pripada poznatom kolu.
32 broja ne pripadaju poznatom kolu.

Prvih pet koordinata lokalnog kvantnog
registra predstavljaju podrzane izbore.

Preostale 32 koordinate predstavljaju
ostale dozvoljene izbore.

Permutacija samo menja bazu registra.

Brojevi koji cine par ne ulaze u njegov
prostor izbora.
"""


def prepare_history(draws):

    records = []

    all_numbers = np.arange(
        N,
        dtype=np.int32,
    )

    for draw in draws:

        numbers = (
            np.asarray(
                draw,
                dtype=np.int32,
            ) - 1
        )

        selected_pairs = numbers[
            PAIR_POSITIONS
        ]

        pair_ids = SPACE.pair_index[
            selected_pairs[:, 0],
            selected_pairs[:, 1],
        ]

        selected_triples = numbers[
            TRIPLE_POSITIONS
        ]

        triple_ids = SPACE.triple_index[
            selected_triples[:, 0],
            selected_triples[:, 1],
            selected_triples[:, 2],
        ]

        outside_mask = np.ones(
            N,
            dtype=np.bool_,
        )

        outside_mask[numbers] = False

        outside = all_numbers[
            outside_mask
        ]

        permutation = np.empty(
            (len(pair_ids), AVAILABLE),
            dtype=np.int32,
        )

        for row, pair in enumerate(
            selected_pairs
        ):

            inside = numbers[
                (numbers != pair[0])
                & (numbers != pair[1])
            ]

            permutation[
                row,
                :POSITIVE,
            ] = inside

            permutation[
                row,
                POSITIVE:,
            ] = outside

        require(
            np.all(pair_ids >= 0),
            "Nepoznat istorijski par."
        )

        require(
            np.all(triple_ids >= 0),
            "Nepoznata istorijska trojka."
        )

        records.append(
            HistoryRecord(
                pair_ids=pair_ids,
                permutation=permutation,
                observed_triples=triple_ids,
            )
        )

    return records


# ================================================================
# KVANTNA FUNKCIJA IZBORA
# ================================================================

"""
Za registrovani par A:

|psi_A> = sum_x a(A,x) |x>

gde x ne pripada A.

Definisemo dva ortogonalna stanja.

|P> predstavlja pet podrzanih izbora.

|M> predstavlja preostala 32 izbora.

Kvantni generator:

G = |P><M| - |M><P|

Hamiltonijan:

H = iG

H je hermitski.

Kvantna evolucija:

U(theta) = exp(-i theta H)
         = exp(theta G)

Rotacija prenosi amplitudu izmedju
dva prostora izbora.

Preostale ortogonalne komponente ostaju
sacuvane.

Redosled istorijskih skupova utice na stanje
jer se baza podskupova menja nakon svakog kola.
"""


def build_choice_basis():

    positive = np.zeros(
        DIM,
        dtype=np.float64,
    )

    negative = np.zeros(
        DIM,
        dtype=np.float64,
    )

    positive[:POSITIVE] = (
        1.0 / math.sqrt(POSITIVE)
    )

    negative[
        POSITIVE:AVAILABLE
    ] = (
        1.0 / math.sqrt(NEGATIVE)
    )

    require(
        abs(
            np.dot(
                positive,
                negative,
            )
        ) < ATOL,
        "Podprostori izbora nisu ortogonalni."
    )

    return (
        positive,
        negative,
    )


POSITIVE_STATE, NEGATIVE_STATE = (
    build_choice_basis()
)


def choice_hamiltonian():

    generator = (
        np.outer(
            POSITIVE_STATE,
            NEGATIVE_STATE,
        )
        - np.outer(
            NEGATIVE_STATE,
            POSITIVE_STATE,
        )
    )

    hamiltonian = (
        1j * generator
    )

    require(
        np.allclose(
            hamiltonian,
            hamiltonian.conj().T,
            atol=ATOL,
            rtol=0.0,
        ),
        "Choice Hamiltonijan nije hermitski."
    )

    return hamiltonian


CHOICE_HAMILTONIAN = (
    choice_hamiltonian()
)


# ================================================================
# QISKIT KVANTNA KOLA
# ================================================================

@lru_cache(maxsize=None)
def choice_circuit(angle):

    circuit = QuantumCircuit(
        QUBITS,
        name="QuantumChoice",
    )

    gate = HamiltonianGate(
        CHOICE_HAMILTONIAN,
        time=float(angle),
    )

    circuit.append(
        gate,
        range(QUBITS),
    )

    return circuit


@lru_cache(maxsize=None)
def compiled_rotation(angle):

    circuit = choice_circuit(
        float(angle)
    )

    operator = real_array(
        Operator(circuit).data,
        "Quantum Choice operator",
    )

    require(
        np.allclose(
            operator.T @ operator,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Choice operator nije unitaran."
    )

    # Tacna redukcija Qiskit operatora
    # na njegova dva aktivna podprostora.

    basis = np.column_stack(
        (
            POSITIVE_STATE,
            NEGATIVE_STATE,
        )
    )

    rotation = (
        basis.T
        @ operator
        @ basis
    )

    reconstructed = (
        np.eye(DIM)
        + basis
        @ (
            rotation
            - np.eye(2)
        )
        @ basis.T
    )

    require(
        np.allclose(
            operator,
            reconstructed,
            atol=ATOL,
            rtol=0.0,
        ),
        "Redukcija Qiskit operatora nije tacna."
    )

    return rotation


# ================================================================
# KVANTNE MEMORIJE 741 PARA
# ================================================================

"""
Pocetna simetricna superpozicija predstavlja
odsustvo izabranog istorijskog pravca.

Ne koristi se kao konacna prediktivna raspodela.

Posle svakog poznatog kola azurira se
21 odgovarajuca kvantna memorija.

Ostale memorije zadrzavaju prethodno stanje.

Parametar decay kontrolise promenu ugla
sa brojem prethodnih azuriranja istog para.
"""


class QuantumChoiceMemory:

    def __init__(
        self,
        parameters,
    ):

        self.parameters = parameters

        self.states = np.full(
            (PAIR_COUNT, N),
            1.0 / math.sqrt(AVAILABLE),
            dtype=np.float64,
        )

        rows = np.arange(
            PAIR_COUNT
        )

        self.states[
            rows,
            SPACE.pairs[:, 0],
        ] = 0.0

        self.states[
            rows,
            SPACE.pairs[:, 1],
        ] = 0.0

        self.visits = np.zeros(
            PAIR_COUNT,
            dtype=np.int64,
        )

        # Direktno iz Qiskit operatora.

        self.base_rotation = (
            compiled_rotation(
                float(parameters.angle)
            )
        )

        self.base_angle = math.atan2(
            float(
                self.base_rotation[0, 1]
            ),
            float(
                self.base_rotation[0, 0]
            ),
        )

    def effective_angles(
        self,
        pair_ids,
    ):

        visits = self.visits[
            pair_ids
        ]

        if self.parameters.decay == 0.0:

            return np.full(
                len(pair_ids),
                self.base_angle,
                dtype=np.float64,
            )

        return (
            self.base_angle
            / np.power(
                1.0 + visits.astype(
                    np.float64
                ),
                self.parameters.decay,
            )
        )

    def update(
        self,
        record,
        direct_qiskit=False,
    ):

        pair_ids = record.pair_ids

        permutation = (
            record.permutation
        )

        rows = pair_ids[:, None]

        local = self.states[
            rows,
            permutation,
        ].copy()

        angles = (
            self.effective_angles(
                pair_ids
            )
        )

        # Projekcije na dva aktivna podprostora.

        positive = (
            np.sum(
                local[:, :POSITIVE],
                axis=1,
            )
            / math.sqrt(POSITIVE)
        )

        negative = (
            np.sum(
                local[:, POSITIVE:],
                axis=1,
            )
            / math.sqrt(NEGATIVE)
        )

        # Tacna grupna primena familije
        # Qiskit rotacija exp(theta G).

        cosine = np.cos(angles)
        sine = np.sin(angles)

        new_positive = (
            cosine * positive
            + sine * negative
        )

        new_negative = (
            -sine * positive
            + cosine * negative
        )

        evolved = local.copy()

        evolved[:, :POSITIVE] += (
            (
                new_positive
                - positive
            )[:, None]
            / math.sqrt(POSITIVE)
        )

        evolved[:, POSITIVE:] += (
            (
                new_negative
                - negative
            )[:, None]
            / math.sqrt(NEGATIVE)
        )

        if direct_qiskit:

            # Poslednje poznato kolo direktno prolazi
            # kroz Qiskit Statevector.evolve.

            direct = np.empty_like(
                evolved
            )

            for index, angle in enumerate(
                angles
            ):

                padded = np.zeros(
                    DIM,
                    dtype=np.complex128,
                )

                padded[:AVAILABLE] = (
                    local[index]
                )

                circuit = choice_circuit(
                    float(angle)
                )

                state = (
                    Statevector(padded)
                    .evolve(circuit)
                )

                amplitudes = real_array(
                    state.data,
                    "Direktna Qiskit memorija",
                )

                require(
                    np.max(
                        np.abs(
                            amplitudes[
                                AVAILABLE:
                            ]
                        )
                    ) < ATOL,
                    "Amplituda je izasla iz aktivnog prostora."
                )

                direct[index] = (
                    amplitudes[:AVAILABLE]
                )

            require(
                np.allclose(
                    direct,
                    evolved,
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Qiskit i grupna evolucija nisu saglasni."
            )

            evolved = direct

        self.states[
            rows,
            permutation,
        ] = evolved

        self.visits[
            pair_ids
        ] += 1

    def norm_error(self):

        norms = np.sum(
            self.states ** 2,
            axis=1,
        )

        return float(
            np.max(
                np.abs(norms - 1.0)
            )
        )

    def verify(self):

        require(
            self.norm_error() < 1.0e-8,
            "Kvantne memorije nisu normalizovane."
        )

        rows = np.arange(
            PAIR_COUNT
        )

        require(
            np.all(
                self.states[
                    rows,
                    SPACE.pairs[:, 0],
                ] == 0.0
            ),
            "Izbor sadrzi prvi element para."
        )

        require(
            np.all(
                self.states[
                    rows,
                    SPACE.pairs[:, 1],
                ] == 0.0
            ),
            "Izbor sadrzi drugi element para."
        )

    def triple_amplitudes(self):

        return (
            self.states[
                SPACE.pair_a,
                SPACE.choice_a,
            ]
            + self.states[
                SPACE.pair_b,
                SPACE.choice_b,
            ]
            + self.states[
                SPACE.pair_c,
                SPACE.choice_c,
            ]
        )


# ================================================================
# KOHERENTNA KONZISTENTNOST TROJKI
# ================================================================

"""
Za trojku T = {a,b,c}:

B(T) =
    amplitude({a,b} -> c)
    + amplitude({a,c} -> b)
    + amplitude({b,c} -> a)

Za sedmorku S:

A(S) = sum_{T subset S, |T|=3} B(T)

Svaka sedmorka sadrzi 35 trojki.

Svaka trojka sadrzi tri funkcije izbora.

Ukupno:

35 * 3 = 105 amplituda

Konacni rezultat:

P(S) = |A(S)|^2 / Z

Sabiranje se izvrsava pre kvadriranja.

Pozitivne i negativne amplitude omogucavaju
konstruktivnu i destruktivnu interferenciju.
"""


def subset_amplitude(
    triple_amplitudes,
    triple_ids,
):

    return float(
        np.sum(
            triple_amplitudes[
                triple_ids
            ]
        )
    )


def direct_combination_amplitude(
    triple_amplitudes,
    combination,
    space=SPACE,
):

    numbers = (
        np.asarray(
            combination,
            dtype=np.int64,
        ) - 1
    )

    triples = numbers[
        TRIPLE_POSITIONS
    ]

    triple_ids = space.triple_index[
        triples[:, 0],
        triples[:, 1],
        triples[:, 2],
    ]

    require(
        np.all(triple_ids >= 0),
        "Nepoznata trojka u kombinaciji."
    )

    return subset_amplitude(
        triple_amplitudes,
        triple_ids,
    )


# ================================================================
# EGZAKTNA NORMALIZACIJA PREKO PRESEKA SKUPOVA
# ================================================================

"""
Potrebno je izracunati:

Z = sum_{|S|=7} A(S)^2

Razvijanjem kvadrata:

Z = sum_{T,U}
    B(T) B(U)
    C(N-|T union U|, 7-|T union U|)

T i U su neuredjene trojke.

Njihov presek ima velicinu:

0, 1, 2 ili 3.

Definisemo:

D3 = sum_T B(T)^2

D2 = sum_par (
         sum_{T sadrzi par} B(T)
     )^2

D1 = sum_broj (
         sum_{T sadrzi broj} B(T)
     )^2

D0 = (sum_T B(T))^2

Za uredjene parove trojki sa tacnim
presekom velicine j dobijamo:

E3 = D3
E2 = D2 - 3 E3
E1 = D1 - 2 E2 - 3 E3
E0 = D0 - E1 - E2 - E3

Zatim:

Z = sum_j E_j * C(N-6+j, 1+j)

Nije potrebna puna enumeracija sedmorki
tokom svakog istorijskog prelaza.
"""


def intersection_coefficients(size):

    return np.asarray(
        [
            math.comb(
                size - 6 + overlap,
                1 + overlap,
            )

            for overlap in range(4)
        ],

        dtype=np.float64,
    )


INTERSECTION_COEFFICIENTS = (
    intersection_coefficients(N)
)


def exact_normalizer(
    amplitudes,
    space=SPACE,
    size=N,
):

    pair_count = len(
        space.pairs
    )

    pair_sum = (
        np.bincount(
            space.pair_a,
            weights=amplitudes,
            minlength=pair_count,
        )
        + np.bincount(
            space.pair_b,
            weights=amplitudes,
            minlength=pair_count,
        )
        + np.bincount(
            space.pair_c,
            weights=amplitudes,
            minlength=pair_count,
        )
    )

    vertex_sum = 0.5 * (
        np.bincount(
            space.pairs[:, 0],
            weights=pair_sum,
            minlength=size,
        )
        + np.bincount(
            space.pairs[:, 1],
            weights=pair_sum,
            minlength=size,
        )
    )

    d3 = float(
        np.sum(
            amplitudes * amplitudes
        )
    )

    d2 = float(
        np.sum(
            pair_sum * pair_sum
        )
    )

    d1 = float(
        np.sum(
            vertex_sum * vertex_sum
        )
    )

    d0 = float(
        np.sum(amplitudes) ** 2
    )

    e3 = d3

    e2 = (
        d2 - 3.0 * e3
    )

    e1 = (
        d1
        - 2.0 * e2
        - 3.0 * e3
    )

    e0 = (
        d0
        - e1
        - e2
        - e3
    )

    intersections = np.asarray(
        (
            e0,
            e1,
            e2,
            e3,
        ),
        dtype=np.float64,
    )

    coefficients = (
        INTERSECTION_COEFFICIENTS
        if size == N
        else intersection_coefficients(
            size
        )
    )

    normalizer = float(
        np.dot(
            coefficients,
            intersections,
        )
    )

    require(
        np.isfinite(normalizer)
        and normalizer > EPS,
        "Neispravna normalizacija skupova."
    )

    return normalizer


# ================================================================
# HRONOLOSKO UCENJE
# ================================================================

"""
Za prelaz t -> t+1:

1. Kvantna memorija prima poznato kolo t.
2. Racunaju se amplitude izbora.
3. Racuna se zajednicka raspodela.
4. Ocenjuje se stvarno kolo t+1.
5. Tek u sledecem koraku kolo t+1 ulazi
   u kvantnu memoriju.

Buduci rezultat ne ucestvuje u sopstvenoj
predikciji.
"""


def chronological_losses(
    records,
    parameters,
    end,
):

    require(
        0 < end < len(records),
        "Neispravan broj istorijskih prelaza."
    )

    memory = QuantumChoiceMemory(
        parameters
    )

    losses = np.empty(
        end,
        dtype=np.float64,
    )

    for index in range(end):

        memory.update(
            records[index]
        )

        amplitudes = (
            memory.triple_amplitudes()
        )

        observed = subset_amplitude(
            amplitudes,
            records[
                index + 1
            ].observed_triples,
        )

        normalizer = exact_normalizer(
            amplitudes
        )

        score = observed * observed

        if score <= 0.0:

            losses[index] = math.inf

        else:

            require(
                score <= normalizer
                + 1.0e-8,
                "Verovatnoca kombinacije je veca od jedan."
            )

            losses[index] = (
                math.log(normalizer)
                - math.log(score)
            )

    memory.verify()

    return losses


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# DETERMINISTICKO UCENJE PARAMETARA
# ================================================================

"""
Ugao kvantne rotacije bira se minimizacijom
negativnog logaritma verovatnoce.

Porodica dinamike decay bira se zasebnom
hronoloskom validacijom.

Parametri testa odredjuju se iskljucivo
pre pocetka test perioda.

Zavrsni ugao se ponovo odredjuje na svim
raspolozivim istorijskim prelazima.
"""


def choose_angle(
    loss_table,
    end,
):

    best_angle = None
    best_nll = math.inf

    for angle, losses in loss_table.items():

        nll = float(
            np.mean(
                losses[:end]
            )
        )

        if nll < best_nll:

            best_nll = nll
            best_angle = angle

    require(
        best_angle is not None,
        "Nije izabran ugao kvantnog ucenja."
    )

    return (
        best_angle,
        best_nll,
    )


def select_dynamics(
    records,
    train_end,
    validation_end,
):

    best_decay = None
    best_validation = math.inf

    for decay in DECAY_VALUES:

        loss_table = {}

        for angle in ANGLE_VALUES:

            parameters = ChoiceParameters(
                angle=angle,
                decay=decay,
            )

            losses = chronological_losses(
                records,
                parameters,
                validation_end,
            )

            loss_table[angle] = losses

        angle, train_nll = (
            choose_angle(
                loss_table,
                train_end,
            )
        )

        validation_nll = float(
            np.mean(
                loss_table[angle][
                    train_end:validation_end
                ]
            )
        )

        if DETAILS:

            print(
                f"DECAY {decay:.2f} | "
                f"ANGLE {angle:.5f} | "
                f"TRAIN {train_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_decay = decay

    require(
        best_decay is not None,
        "Nema validne dinamike izbora."
    )

    return (
        best_decay,
        best_validation,
    )


def evaluate_and_refit(
    records,
    decay,
    validation_end,
):

    transition_count = (
        len(records) - 1
    )

    loss_table = {}

    for angle in ANGLE_VALUES:

        parameters = ChoiceParameters(
            angle=angle,
            decay=decay,
        )

        loss_table[angle] = (
            chronological_losses(
                records,
                parameters,
                transition_count,
            )
        )

    # Izbor parametra koristi samo deo pre testa.

    test_angle, _ = choose_angle(
        loss_table,
        validation_end,
    )

    test_nll = float(
        np.mean(
            loss_table[test_angle][
                validation_end:
            ]
        )
    )

    # Zavrsni izbor ukljucuje sve prelaze.

    final_angle, final_nll = (
        choose_angle(
            loss_table,
            transition_count,
        )
    )

    final_parameters = ChoiceParameters(
        angle=final_angle,
        decay=decay,
    )

    return (
        final_parameters,
        test_nll,
        final_nll,
    )


# ================================================================
# NEXT KVANTNA RASPODELA
# ================================================================

def build_next_distribution(
    records,
    parameters,
):

    memory = QuantumChoiceMemory(
        parameters
    )

    for record in records[:-1]:

        memory.update(
            record
        )

    # Poslednje poznato kolo se direktno
    # propagira kroz Qiskit Statevector.

    memory.update(
        records[-1],
        direct_qiskit=True,
    )

    memory.verify()

    amplitudes = (
        memory.triple_amplitudes()
    )

    normalizer = exact_normalizer(
        amplitudes
    )

    require(
        int(
            np.sum(memory.visits)
        ) == len(records) * math.comb(K, 2),
        "Nisu obradjena sva istorijska azuriranja."
    )

    return Distribution(
        triple_amplitudes=amplitudes,
        normalizer=normalizer,
        memory_norm_error=memory.norm_error(),
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Svaka sortirana sedmorka ima jedinstvenu
centralnu poziciju:

a < b < c < pivot < d < e < f

Leva trojka L.
Desna trojka R.

Ukupno 35 trojki delimo na:

1 trojku L
1 trojku R

3 trojke sa dva leva broja i pivotom
3 trojke sa dva desna broja i pivotom

9 trojki sa dva leva i jednim desnim brojem
9 trojki sa jednim levim i dva desna broja

9 trojki sa levim brojem, pivotom i desnim brojem

Ukupno:

1 + 1 + 3 + 3 + 9 + 9 + 9 = 35

Pretraga je blokovska.

Zadrzavaju se sve realne amplitude,
ukljucujuci njihov predznak.
"""


@lru_cache(maxsize=None)
def triples_between(
    start,
    stop,
):

    triples = np.asarray(
        list(
            itertools.combinations(
                range(start, stop),
                3,
            )
        ),
        dtype=np.int16,
    )

    return triples.reshape(
        -1,
        3,
    )


def amplitude_tensor(
    amplitudes,
    space,
    size,
):

    tensor = np.zeros(
        (size, size, size),
        dtype=np.float64,
    )

    triples = space.triples

    for permutation in itertools.permutations(
        range(3)
    ):

        tensor[
            triples[:, permutation[0]],
            triples[:, permutation[1]],
            triples[:, permutation[2]],
        ] = amplitudes

    return tensor


def side_amplitudes(
    tensor,
    triples,
    pivot,
):

    a = triples[:, 0]
    b = triples[:, 1]
    c = triples[:, 2]

    return (
        tensor[a, b, c]
        + tensor[a, b, pivot]
        + tensor[a, c, pivot]
        + tensor[b, c, pivot]
    )


def left_boundary_runs(
    triples,
    pivot,
):

    first = (
        triples[:, 2]
        == pivot - 1
    )

    second = (
        first
        & (
            triples[:, 1]
            == pivot - 2
        )
    )

    third = (
        second
        & (
            triples[:, 0]
            == pivot - 3
        )
    )

    return (
        first.astype(np.int8)
        + second.astype(np.int8)
        + third.astype(np.int8)
    )


def right_boundary_runs(
    triples,
    pivot,
):

    first = (
        triples[:, 0]
        == pivot + 1
    )

    second = (
        first
        & (
            triples[:, 1]
            == pivot + 2
        )
    )

    third = (
        second
        & (
            triples[:, 2]
            == pivot + 3
        )
    )

    return (
        first.astype(np.int8)
        + second.astype(np.int8)
        + third.astype(np.int8)
    )


def block_amplitudes(
    tensor,
    left,
    right,
    pivot,
    left_base,
    right_base,
):

    amplitudes = (
        left_base[:, None]
        + right_base[None, :]
    )

    side_pairs = (
        (0, 1),
        (0, 2),
        (1, 2),
    )

    # Devet trojki sa dva leva i jednim desnim.

    for a, b in side_pairs:

        for c in range(3):

            amplitudes += tensor[
                left[:, a, None],
                left[:, b, None],
                right[None, :, c],
            ]

    # Devet trojki sa jednim levim i dva desna.

    for a in range(3):

        for b, c in side_pairs:

            amplitudes += tensor[
                left[:, a, None],
                right[None, :, b],
                right[None, :, c],
            ]

    # Devet trojki sa centralnim brojem.

    for a in range(3):

        for b in range(3):

            amplitudes += tensor[
                left[:, a, None],
                pivot,
                right[None, :, b],
            ]

    return amplitudes


def exact_global_map(
    distribution,
    space=SPACE,
    size=N,
):

    tensor = amplitude_tensor(
        distribution.triple_amplitudes,
        space,
        size,
    )

    best_score = -math.inf
    best_combination = None
    best_amplitude = None

    checked = 0
    total_mass = 0.0

    for pivot in range(
        3,
        size - 3,
    ):

        left = triples_between(
            0,
            pivot,
        )

        right = triples_between(
            pivot + 1,
            size,
        )

        if len(left) == 0:
            continue

        if len(right) == 0:
            continue

        left_base = side_amplitudes(
            tensor,
            left,
            pivot,
        )

        right_base = side_amplitudes(
            tensor,
            right,
            pivot,
        )

        left_runs = left_boundary_runs(
            left,
            pivot,
        )

        right_runs = right_boundary_runs(
            right,
            pivot,
        )

        batch_rows = max(
            1,
            MAP_BATCH // len(right),
        )

        checked += (
            len(left)
            * len(right)
        )

        for start in range(
            0,
            len(left),
            batch_rows,
        ):

            end = min(
                start + batch_rows,
                len(left),
            )

            amplitudes = block_amplitudes(
                tensor,
                left[start:end],
                right,
                pivot,
                left_base[start:end],
                right_base,
            )

            scores = (
                amplitudes
                * amplitudes
            )

            # Suma svih kombinacija pre ogranicenja NEXT.

            total_mass += float(
                np.sum(
                    scores,
                    dtype=np.float64,
                )
            )

            invalid = (
                left_runs[
                    start:end,
                    None,
                ]
                + 1
                + right_runs[None, :]
                > MAX_RUN
            )

            scores[invalid] = -np.inf

            flat_index = int(
                np.argmax(scores)
            )

            row, column = (
                np.unravel_index(
                    flat_index,
                    scores.shape,
                )
            )

            score = float(
                scores[row, column]
            )

            if not np.isfinite(score):
                continue

            if score < best_score:
                continue

            selected_left = (
                left[start + row]
            )

            selected_right = (
                right[column]
            )

            combination = (
                tuple(
                    int(value) + 1
                    for value in selected_left
                )
                + (pivot + 1,)
                + tuple(
                    int(value) + 1
                    for value in selected_right
                )
            )

            if (
                score > best_score
                or (
                    score == best_score
                    and (
                        best_combination is None
                        or combination < best_combination
                    )
                )
            ):

                best_score = score

                best_combination = (
                    combination
                )

                best_amplitude = float(
                    amplitudes[
                        row,
                        column,
                    ]
                )

    expected_count = math.comb(
        size,
        K,
    )

    require(
        checked == expected_count,
        "Globalni MAP nije obradio sve kombinacije."
    )

    require(
        best_combination is not None,
        "Globalni MAP nema resenje."
    )

    require(
        math.isclose(
            total_mass,
            distribution.normalizer,
            rel_tol=1.0e-8,
            abs_tol=1.0e-8,
        ),
        "Enumeracija i normalizacija preseka nisu saglasne."
    )

    reference = (
        direct_combination_amplitude(
            distribution.triple_amplitudes,
            best_combination,
            space,
        )
    )

    require(
        math.isclose(
            reference,
            best_amplitude,
            rel_tol=1.0e-9,
            abs_tol=1.0e-10,
        ),
        "Direktna i blokovska amplituda nisu saglasne."
    )

    probability = (
        best_score
        / distribution.normalizer
    )

    require(
        probability > 0.0
        and probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    require(
        maximum_run(best_combination)
        <= MAX_RUN,
        "NEXT ima nedozvoljen niz."
    )

    if size == N:

        verify_combination(
            best_combination
        )

    return Prediction(
        combination=best_combination,
        probability=probability,
        amplitude=best_amplitude,
        checked=checked,
        enumerated_mass=total_mass,
    )


# ================================================================
# INTERNA PROVERA KOMBINATORNOG PROSTORA
# ================================================================

def check_combinatorial_space():

    require(
        len(SPACE.pairs) == 741,
        "Pogresan broj parova."
    )

    require(
        len(SPACE.triples) == 9139,
        "Pogresan broj trojki."
    )

    require(
        len(PAIR_POSITIONS) == 21,
        "Sedmorka nema 21 par."
    )

    require(
        len(TRIPLE_POSITIONS) == 35,
        "Sedmorka nema 35 trojki."
    )

    require(
        len(TRIPLE_POSITIONS) * 3 == 105,
        "Pogresan broj funkcija izbora."
    )

    require(
        TOTAL_COMBINATIONS == 15380937,
        "Pogresan broj sedmorki."
    )


# ================================================================
# INTERNA PROVERA QISKIT FUNKCIJE IZBORA
# ================================================================

def check_choice_evolution():

    values = np.sin(
        np.arange(
            1,
            AVAILABLE + 1,
            dtype=np.float64,
        ) * 0.731
    )

    values = normalize_vector(
        values
    )

    padded = np.zeros(
        DIM,
        dtype=np.complex128,
    )

    padded[:AVAILABLE] = (
        values
    )

    for angle in (
        -0.45,
        -0.015,
        0.0,
        0.015,
        0.45,
    ):

        rotation = compiled_rotation(
            angle
        )

        circuit = choice_circuit(
            angle
        )

        direct = (
            Statevector(padded)
            .evolve(circuit)
        )

        direct_values = real_array(
            direct.data,
            "Interna Qiskit provera",
        )

        positive = float(
            np.dot(
                POSITIVE_STATE,
                padded.real,
            )
        )

        negative = float(
            np.dot(
                NEGATIVE_STATE,
                padded.real,
            )
        )

        rotated = (
            rotation
            @ np.asarray(
                [
                    positive,
                    negative,
                ]
            )
        )

        analytical = (
            padded.real
            + (
                rotated[0]
                - positive
            ) * POSITIVE_STATE
            + (
                rotated[1]
                - negative
            ) * NEGATIVE_STATE
        )

        require(
            np.allclose(
                analytical,
                direct_values,
                atol=ATOL,
                rtol=0.0,
            ),
            "Qiskit rotacija nije saglasna sa redukcijom."
        )


# ================================================================
# INTERNA PROVERA MEMORIJE
# ================================================================

def check_choice_memory():

    draws = np.asarray(
        [
            [1, 2, 5, 9, 17, 24, 39],
            [1, 2, 6, 11, 19, 27, 38],
            [1, 2, 8, 13, 20, 30, 37],
            [1, 2, 7, 15, 21, 32, 36],
        ],
        dtype=np.int64,
    )

    records = prepare_history(
        draws
    )

    for decay in DECAY_VALUES:

        parameters = ChoiceParameters(
            angle=0.045,
            decay=decay,
        )

        first = QuantumChoiceMemory(
            parameters
        )

        second = QuantumChoiceMemory(
            parameters
        )

        for record in records:

            first.update(
                record
            )

        for record in records:

            second.update(
                record,
                direct_qiskit=True,
            )

        require(
            np.allclose(
                first.states,
                second.states,
                atol=ATOL,
                rtol=0.0,
            ),
            "Interna provera kvantne memorije nije uspela."
        )

        first.verify()
        second.verify()

        require(
            np.sum(first.visits)
            == len(records) * 21,
            "Pogresan broj istorijskih azuriranja."
        )


# ================================================================
# INTERNA PROVERA NORMALIZACIJE I GLOBALNOG MAP
# ================================================================

def check_exact_normalization_and_map():

    size = 12

    space = build_space(
        size
    )

    coordinates = np.arange(
        1,
        len(space.triples) + 1,
        dtype=np.float64,
    )

    test_amplitudes = (

        np.sin(
            coordinates * 0.713
        ),

        np.cos(
            coordinates * 0.337
        )
        + 0.17
        * np.sin(
            coordinates * 0.931
        ),

        np.ones(
            len(space.triples),
            dtype=np.float64,
        ),

    )

    for amplitudes in test_amplitudes:

        normalizer = exact_normalizer(
            amplitudes,
            space,
            size,
        )

        brute_mass = 0.0
        brute_maximum = -math.inf

        for combination in itertools.combinations(
            range(1, size + 1),
            K,
        ):

            amplitude = (
                direct_combination_amplitude(
                    amplitudes,
                    combination,
                    space,
                )
            )

            score = amplitude ** 2

            brute_mass += score

            if (
                maximum_run(combination)
                <= MAX_RUN
            ):

                brute_maximum = max(
                    brute_maximum,
                    score,
                )

        require(
            math.isclose(
                normalizer,
                brute_mass,
                rel_tol=1.0e-9,
                abs_tol=1.0e-8,
            ),
            "Normalizacija preko preseka nije egzaktna."
        )

        distribution = Distribution(
            triple_amplitudes=amplitudes,
            normalizer=normalizer,
            memory_norm_error=0.0,
        )

        prediction = exact_global_map(
            distribution,
            space,
            size,
        )

        require(
            math.isclose(
                prediction.probability,
                brute_maximum / brute_mass,
                rel_tol=1.0e-9,
                abs_tol=1.0e-12,
            ),
            "Globalni MAP nije jednak potpunoj pretrazi."
        )


# ================================================================
# INTERNA PROVERA GRANICNOG SLUCAJA
# ================================================================

def check_symmetric_boundary():

    amplitude = 0.73

    amplitudes = np.full(
        TRIPLE_COUNT,
        amplitude,
        dtype=np.float64,
    )

    normalizer = exact_normalizer(
        amplitudes
    )

    expected = (
        TOTAL_COMBINATIONS
        * (
            math.comb(K, 3)
            * amplitude
        ) ** 2
    )

    require(
        math.isclose(
            normalizer,
            expected,
            rel_tol=1.0e-9,
            abs_tol=1.0e-7,
        ),
        "Simetricni granicni slucaj nije ispravan."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
        ],
        dtype=np.int64,
    )

    records = prepare_history(
        draws
    )

    parameters = ChoiceParameters(
        angle=0.015,
        decay=0.5,
    )

    complete = chronological_losses(
        records,
        parameters,
        len(records) - 1,
    )

    for end in range(
        1,
        len(records),
    ):

        prefix = chronological_losses(
            records[:end + 1],
            parameters,
            end,
        )

        require(
            np.allclose(
                prefix,
                complete[:end],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola uticu na ranije predikcije."
        )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_combinatorial_space()

    check_choice_evolution()

    check_choice_memory()

    check_exact_normalization_and_map()

    check_symmetric_boundary()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    records = prepare_history(
        draws
    )

    transition_count = (
        len(records) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija.
    # ------------------------------------------------------------

    decay, validation_nll = (
        select_dynamics(
            records,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Nezavisan test i zavrsno ucenje.
    # ------------------------------------------------------------

    (
        final_parameters,
        test_nll,
        final_nll,
    ) = evaluate_and_refit(
        records,
        decay,
        validation_end,
    )

    # ------------------------------------------------------------
    # 3. Kompletna kvantna istorija.
    # ------------------------------------------------------------

    distribution = (
        build_next_distribution(
            records,
            final_parameters,
        )
    )

    # ------------------------------------------------------------
    # 4. Egzaktna globalna pretraga.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    require(
        prediction.checked
        == TOTAL_COMBINATIONS,
        "Nisu obradjene sve kombinacije."
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"PAIR MEMORY | {PAIR_COUNT}"
        )

        print(
            f"TRIPLES     | {TRIPLE_COUNT}"
        )

        print(
            f"ANGLE       | {final_parameters.angle:.8f}"
        )

        print(
            f"DECAY       | {final_parameters.decay:.8f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"NORM ERROR  | {distribution.memory_norm_error:.12e}"
        )

        print(
            f"SET MASS    | {distribution.normalizer:.10e}"
        )

        print(
            f"ENUM MASS   | {prediction.enumerated_mass:.10e}"
        )

        print(
            f"CHECKED     | {prediction.checked}"
        )

        print(
            f"AMPLITUDE   | {prediction.amplitude:.12f}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        parameters=final_parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA ISTIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        amplitudes_a = (
            first.distribution.triple_amplitudes
        )

        amplitudes_b = (
            second.distribution.triple_amplitudes
        )

        normalized_a = normalize_vector(
            amplitudes_a
        )

        normalized_b = normalize_vector(
            amplitudes_b
        )

        overlap = float(
            np.dot(
                normalized_a,
                normalized_b,
            ) ** 2
        )

        overlap = min(
            1.0,
            max(
                0.0,
                overlap,
            ),
        )

        same_amplitudes = (
            np.allclose(
                normalized_a,
                normalized_b,
                atol=1.0e-11,
                rtol=1.0e-10,
            )
            or np.allclose(
                normalized_a,
                -normalized_b,
                atol=1.0e-11,
                rtol=1.0e-10,
            )
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if same_amplitudes:

            print(
                "UPOZORENJE | Jednake amplitude podskupova."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicite amplitude izbora daju isti MAP."
            )

        print(
            f"TRIPLE OVERLAP | {overlap:.12f}"
        )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum ZFC Axiom of Choice V1"
    )

    print(
        "741 Quantum Memories | 9139 Subsets"
    )

    print(
        "105 Coherent Choices | Qiskit 6 Qubits"
    )

    print(
        "Set Intersection Normalization | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum ZFC Axiom of Choice V1
741 Quantum Memories | 9139 Subsets
105 Coherent Choices | Qiskit 6 Qubits
Set Intersection Normalization | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54842267
TEST       | NLL 16.54789015
NEXT       | 01 05 17 21 29 33 36

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54782581
TEST       | NLL 16.54775872
NEXT       | 06 10 17 24 25 31 37

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54817743
TEST       | NLL 16.55159087
NEXT       | 05 07 15 18 19 29 30

==================================================================
"""



"""
Funkcija izbora nad porodicama skupova.
- Skupovi — istorijska kola predstavljam kao neuređene skupove.
- Podskupovi — analiziram odnose između različitih podskupova istorijskih sedmorki.
- Quantum Choice Function — učim kvantne amplitude izbora elemenata koji dopunjavaju podskup.
- Konzistentnost izbora — proveravam koliko različiti podskupovi podržavaju istu sedmorku.
- NEXT — globalni maksimum zajedničke raspodele.
Ovo je moja prediktivna adaptacija ideje funkcije izbora. 

Za konačne skupove sam aksiom izbora nije neophodan.


- 741 kvantna memorija za sve neuređene parove.
- 9.139 mogućih trojki.
- 105 amplituda izbora za svaku sedmorku.
- Qiskit Hamiltonijan za učenje funkcije izbora.
- Koherentna interferencija različitih podskupova.
- Egzaktna normalizacija preko preseka skupova.
- Globalni MAP svih 15.380.937 kombinacija.


Prediktivni deo koristi kvantne amplitude, bez klasičnog ML modela. 
Klasična numerika obavlja izbor parametara i kombinatorno dekodiranje.


Provereno: konstrukcija 105 amplituda, formule preseka skupova, hronološki indeksi, definicije funkcija. 

Nezavisna provera normalizacije kompletnom enumeracijom. 
"""
