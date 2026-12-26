"""Gera eval/real/questions.json a partir das perguntas abaixo e valida a evidência no corpus.

Cada pergunta traz uma `evidence`: trecho curto e literal do corpus que contém a resposta. Os trechos
relevantes são TODOS os chunks que contêm essa evidência (independe da estrutura de seções).
As perguntas foram escritas lendo o texto, antes de qualquer execução do recuperador.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag_cambio.ingest import build_chunks  # noqa: E402

IN_SCOPE = [
    ("Existe algum limite de valor para fazer operações de câmbio?", "podem ser realizadas livremente, sem limitação de valor"),
    ("Quem está autorizado a realizar operações no mercado de câmbio?", "podem ser realizadas somente por meio de instituições autorizadas"),
    ("Quem fica responsável por indicar a finalidade da operação de câmbio?", "É de responsabilidade do cliente a classificação da finalidade"),
    ("O banco precisa ajudar o cliente a indicar a finalidade da operação?", "prestarão orientação e suporte técnico, inclusive por meio virtual"),
    ("A taxa do dólar é definida pelo Banco Central ou combinada entre as partes?", "A taxa de câmbio é livremente pactuada"),
    ("Até quanto posso viajar com dinheiro em espécie sem passar por um banco de câmbio?", "até US$ 10.000,00"),
    ("O que acontece com o dinheiro que passa do limite de porte em espécie?", "perdimento do valor excedente"),
    ("Quem aplica a pena de perdimento sobre valores em espécie?", "Auditor-Fiscal da Receita Federal"),
    ("Posso vender dólares para outra pessoa física sem usar instituição autorizada?", "até US$ 500,00"),
    ("Em que situações um contrato no Brasil pode prever pagamento em moeda estrangeira?", "estipulação de pagamento em moeda estrangeira de obrigações exequíveis"),
    ("Qual a consequência de prever pagamento em dólar fora dos casos permitidos?", "nula de pleno direito"),
    ("Contrato de aluguel de imóvel no Brasil pode ser cobrado em moeda estrangeira?", "exceto nos contratos de locação de imóveis"),
    ("Como a lei trata o investimento vindo de fora em comparação ao nacional?", "tratamento jurídico idêntico ao concedido ao capital nacional"),
    ("Quem a lei considera não residente?", "pessoa física ou jurídica residente, domiciliada ou com sede no exterior"),
    ("Quem autoriza e supervisiona as corretoras de câmbio?", "sociedades corretoras de títulos e valores mobiliários, das sociedades corretoras de câmbio"),
    ("O Banco Central pode exigir menos burocracia para operações menores?", "critério de proporcionalidade"),
    ("As instituições de câmbio têm que prevenir lavagem de dinheiro?", "lavagem de dinheiro e o financiamento do terrorismo"),
    ("É permitido compensar créditos entre uma empresa brasileira e uma estrangeira sem passar pelo câmbio?", "compensação privada de créditos"),
    ("O Banco Central pode divulgar dados individuais coletados para estatísticas?", "guardarão sigilo sobre as informações individuais"),
    ("Qual o teto do encargo quando se cancela um câmbio que cobria adiantamento em reais?", "encargo financeiro não superior a 100%"),
    ("As contas em reais de estrangeiros têm as mesmas regras das de brasileiros?", "mesmo tratamento das contas em reais de titularidade de residentes"),
    ("Quantos códigos de finalidade os bancos tinham de usar nas operações com clientes?", "cerca de 180 códigos"),
    ("Para operações de até quanto a lista de códigos de finalidade caiu para dez?", "reduzidos para dez os códigos"),
    ("Qual o teto por movimentação numa conta de pagamento pré-paga em reais de quem mora fora?", "limite de R$100 mil"),
    ("Foi preciso fazer análise de impacto regulatório da resolução?", "análise de impacto regulatório"),
    ("Em que período ficou aberta a consulta pública sobre a minuta?", "12 de maio e 1º de julho de 2022"),
    ("Uma instituição de pagamento pode levar ou trazer mais de dez mil dólares em espécie?", "instituições de pagamento autorizadas a operar no mercado de câmbio não poderão"),
    ("A informação de aval deixou de ser exigida nas operações de câmbio?", "eliminada a necessidade de informação de aval"),
    ("Desde quando era obrigatório trazer ao Brasil o dinheiro das exportações?", "obrigatoriedade de ingresso no Brasil dos recursos resultantes das exportações"),
    ("Qual era a multa por não trazer de volta a receita de exportação?", "multa pecuniária de até 200%"),
    ("Quanto da receita de exportação podia ficar no exterior em 2006?", "percentual de 30% como limite"),
    ("Desde quando o exportador pode manter toda a receita no exterior?", "100% dos recursos relativos ao recebimento de suas exportações"),
    ("O que significa a sigla VET numa operação de câmbio?", "Valor Efetivo Total (VET), que considera a taxa de câmbio"),
    ("Quando começou a flexibilização do mercado de câmbio no Brasil?", "criação do mercado de câmbio de taxas flutuantes"),
    ("O que é eFX?", "passaram a ser referidos pelo termo eFX"),
    ("Qual o limite para transferir dinheiro entre contas do cliente no país e no exterior pelo eFX?", "entre contas mantidas pelo cliente no País e no exterior"),
    ("Quanto diminuiu o número de códigos de classificação em 2014?", "redução de aproximadamente 40% da quantidade de códigos"),
    ("Como se pode registrar digitalmente que o cliente concordou com o contrato de câmbio?", "gravação de imagem ou de voz"),
    ("Quantos artigos tem a lei nova em comparação com as normas que ela substituiu?", "A nova lei possui apenas 29 artigos"),
    ("Qual percentual das instituições achou o câmbio mais ágil depois da lei?", "84% das instituições financeiras informaram"),
    ("Em quanto caíram os pedidos administrativos de informação?", "redução de 50% nos requerimentos administrativos"),
    ("Quais são os três objetivos principais da lei segundo o diretor de regulação?", "Trazer segurança jurídica"),
    ("Quais as principais características da Lei 14.286 apresentadas pelo diretor?", "Não discriminação do capital estrangeiro"),
    ("A lei tem relação com a entrada do Brasil na OCDE?", "Códigos de Liberalização"),
    ("Desde quando vigoravam algumas das regras antigas de câmbio?", "dispositivos em vigor desde 1920"),
    ("Quantos dispositivos legais tratavam do tema antes da nova lei?", "38 dispositivos legais"),
]

OUT_OF_SCOPE = [
    "Qual a cotação do dólar hoje?",
    "Como declarar criptomoedas no imposto de renda?",
    "Qual a previsão do tempo em Curitiba amanhã?",
    "Quem ganhou a Copa do Mundo de 2022?",
    "Como funciona o financiamento imobiliário na Caixa?",
    "Qual a taxa Selic atual?",
    "Quanto custa uma passagem aérea para Lisboa?",
    "Como fazer um bolo de cenoura?",
    "O que é o Pix parcelado e como contratar?",
    "Quais as faixas do imposto de renda de pessoa física?",
    "Como abrir conta em uma corretora de ações?",
    "Qual o salário de um analista de câmbio?",
    "O que diz a Lei Geral de Proteção de Dados sobre consentimento?",
    "Como funciona a mineração de Bitcoin?",
    "Qual o percentual de IOF nas compras internacionais no cartão?",
    "Qual a alíquota de imposto de renda sobre remessas ao exterior?",
]


# Segundo conjunto de teste, escrito DEPOIS de congelar a configuração (e5 + título + cross-encoder), sobre a minuta da
# Resolução BCB 277 (anexo do voto) e trechos das apresentações que não entraram em dev nem no primeiro teste.
HOLDOUT2 = [
    ("A instituição pode dispensar documentos comprobatórios de uma operação de câmbio?", "pode requisitar ou dispensar, conforme sua avaliação, informações e documentos comprobatórios"),
    ("Em que prazos podem ser liquidadas as operações de câmbio entre clientes e bancos?", "contratadas para liquidação pronta ou futura"),
    ("Qual taxa usar para converter em dólar uma operação feita em outra moeda estrangeira?", "taxas de câmbio mais recentemente disponível para a data do evento"),
    ("O que entra no cálculo do Valor Efetivo Total de uma operação?", "os tributos que incidem sobre a operação de câmbio e as tarifas eventualmente cobradas"),
    ("O que o banco deve avisar ao cliente num pagamento antecipado ao exterior?", "o comprador da moeda estrangeira deve providenciar o retorno ao País dos recursos correspondentes"),
    ("Os bancos podem trocar moeda em espécie por moeda escritural entre si?", "moeda estrangeira em espécie em moeda estrangeira escritural"),
    ("Que informação deve constar na averbação de uma operação de câmbio de exportação com adiantamento?", "averbação contendo a informação sobre o valor adiantado"),
    ("Como se desfaz uma operação de câmbio, por cancelamento?", "cancelamento da operação de câmbio ocorre mediante consenso das partes"),
    ("O que é a posição de câmbio?", "A posição de câmbio é representada pelo saldo das operações de câmbio"),
    ("Com quanta antecedência pode-se antecipar o pagamento de uma importação?", "trezentos e sessenta dias"),
    ("Quais compras o eFX permite fazer?", "aquisição de bens e serviços, no País ou no exterior"),
    ("O cartão pré-pago internacional pode ter saldo em mais de uma moeda?", "aporte de valores denominados em mais de uma moeda estrangeira"),
    ("Os recursos de contas em moeda estrangeira no país podem ser aplicados no mercado internacional?", "livremente aplicados no mercado internacional"),
    ("Quem pode abrir conta em moeda estrangeira no Brasil?", "contas de depósito em moeda estrangeira no País podem ser abertas, mantidas e encerradas"),
    ("Em quanto tempo a instituição compradora deve registrar a operação no Sistema Câmbio?", "até trinta minutos após o ajuste das condições"),
    ("O banco pode fazer operações de câmbio com instituição estrangeira?", "instituição do exterior sujeita à regulação e à supervisão financeira em seu país de origem"),
    ("Contas em reais de não residentes seguem as mesmas condições das de residentes?", "nas mesmas condições nas quais podem abrir e manter tais contas tituladas por residentes"),
    ("Que bancos podem fazer todas as operações do mercado de câmbio?", "bancos e a Caixa Econômica Federal: todas as operações do mercado de câmbio"),
    ("Qual o valor mínimo para informar crédito externo ao Banco Central no sistema próprio?", "US$ 1 milhão para crédito externo em geral"),
    ("E qual o valor mínimo para informar investimento direto estrangeiro?", "US$ 100 mil para investimento direto"),
    ("Qual percentual de instituições viu maior alinhamento da regulação brasileira aos padrões internacionais?", "76% das instituições financeiras indicaram um maior alinhamento"),
    ("Qual percentual das instituições já moderniza os procedimentos das contas de não residentes?", "91% das instituições financeiras já modernizaram"),
    ("O dinheiro de investimento estrangeiro precisa ingressar no Brasil para ser considerado capital estrangeiro?", "dispensa de ingresso no Brasil para o valor ser considerado capital estrangeiro"),
    ("Qual o prazo antigo que o importador tinha antes de pagar multa por atraso?", "atraso de cerca de 180 dias"),
]
OOS2 = [
    "Como calcular o IOF de uma remessa internacional?",
    "Qual o limite de saque em caixas eletrônicos no exterior?",
    "Como funciona o Open Finance no Brasil?",
    "Qual a diferença entre CDB e LCI?",
    "Quanto rende a poupança hoje?",
    "Como transferir dinheiro pelo Wise ou Remessa Online?",
    "Qual o prazo para pedir restituição do imposto de renda?",
    "O que é a regra dos 4% de aposentadoria?",
]


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def main() -> int:
    chunks = build_chunks(ROOT / "docs_bcb")
    texts = [norm(c.text) for c in chunks]
    out, bad = [], []
    for n, (question, evidence) in enumerate(IN_SCOPE, 1):
        match = [i for i, t in enumerate(texts) if norm(evidence) in t]
        if not 1 <= len(match) <= 4:
            bad.append((n, evidence, len(match)))
        out.append({"id": f"r{n:02d}", "split": "dev" if n % 2 else "test", "type": "in_scope", "question": question, "evidence": evidence})
    for n, question in enumerate(OUT_OF_SCOPE, 1):
        out.append({"id": f"o{n:02d}", "split": "dev" if n % 2 else "test", "type": "out_of_scope", "question": question})
    for n, (question, evidence) in enumerate(HOLDOUT2, 1):
        match = [i for i, t in enumerate(texts) if norm(evidence) in t]
        if not 1 <= len(match) <= 4:
            bad.append((f"h{n}", evidence, len(match)))
        out.append({"id": f"h{n:02d}", "split": "test2", "type": "in_scope", "question": question, "evidence": evidence})
    for n, question in enumerate(OOS2, 1):
        out.append({"id": f"p{n:02d}", "split": "test2", "type": "out_of_scope", "question": question})
    if bad:
        print("EVIDÊNCIA INVÁLIDA:", *bad, sep="\n  ")
        return 1
    (Path(__file__).parent / "questions.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"dev/test: {len(IN_SCOPE)} no escopo + {len(OUT_OF_SCOPE)} fora; test2: {len(HOLDOUT2)} + {len(OOS2)}; chunks: {len(chunks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
