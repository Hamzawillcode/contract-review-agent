"""Natural-language questions for the generator evaluation, one per CUAD category.

WHY THESE EXIST. CUAD's own "question" is an annotation instruction, not a question:
    'Highlight the parts (if any) of this contract related to "Governing Law" that should be
     reviewed by a lawyer. Details: Which state/country's law governs the interpretation of the contract?'
Its answer is a set of highlighted spans, not a sentence, so it is not a free-form QA question.
The questions below were CONSTRUCTED BY CLAUDE CODE (Phase 1.3) from CUAD's category
descriptions. They are not expert-authored and are labelled as such in every dataset record.
CUAD's original question is kept next to each one for traceability.

ANSWER TYPES.
  short  - the answer is a short value (a name, date, place or duration). Reference: CUAD's
           human-input answer from master_clauses.csv (e.g. "New York", "3/12/99", "30 days").
  clause - the answer describes what a clause provides. Reference: the expert-highlighted clause
           text (CUAD spans). CUAD's Yes/No column is used only to confirm presence.
Expiration Date is a clause-type question: its CUAD answer is often a date the annotator
computed (e.g. "five years from the Effective Date" -> "10/24/10"), which the clause text alone
does not state, so it cannot serve as an exact-match reference.
"""

from __future__ import annotations

QUESTION_SOURCE = "constructed by Claude Code (Phase 1.3) from the CUAD category description; not expert-authored"

SHORT = "short"
CLAUSE = "clause"
DATE_CATEGORIES = frozenset({"Agreement Date", "Effective Date"})

# category -> (question, answer type)
QUESTIONS: dict[str, tuple[str, str]] = {
    "Document Name": ("What is the name or title of this agreement?", SHORT),
    "Parties": ("Who are the parties to this agreement?", SHORT),
    "Agreement Date": ("What is the date of this agreement?", SHORT),
    "Effective Date": ("On what date does this agreement become effective?", SHORT),
    "Expiration Date": ("When does the initial term of this agreement expire?", CLAUSE),
    "Renewal Term": ("After the initial term, how is the agreement renewed or extended, and for how long?", SHORT),
    "Notice Period To Terminate Renewal": ("How much notice must be given to prevent the agreement from renewing?", SHORT),
    "Governing Law": ("Which jurisdiction's law governs this agreement?", SHORT),
    "Most Favored Nation": ("Is a party entitled to the better terms if a third party is offered better terms (most-favoured-nation protection)? If so, what does the clause provide?", CLAUSE),
    "Non-Compete": ("Is a party restricted from competing with the other party or from operating in a certain business, territory or sector? If so, what is the restriction?", CLAUSE),
    "Exclusivity": ("Does the agreement contain an exclusive dealing commitment, such as exclusive supply, exclusive purchasing or a ban on working with third parties? If so, what is it?", CLAUSE),
    "No-Solicit Of Customers": ("Is a party restricted from soliciting or contracting with the other party's customers or partners? If so, what is the restriction?", CLAUSE),
    "Competitive Restriction Exception": ("Are there exceptions or carve-outs to the agreement's non-compete, exclusivity or customer non-solicitation restrictions? If so, what are they?", CLAUSE),
    "No-Solicit Of Employees": ("Is a party restricted from soliciting or hiring the other party's employees or contractors? If so, what is the restriction?", CLAUSE),
    "Non-Disparagement": ("Is a party required not to disparage the other party? If so, what does the clause say?", CLAUSE),
    "Termination For Convenience": ("Can a party terminate the agreement without cause, for example simply by giving notice? If so, on what terms?", CLAUSE),
    "Rofr/Rofo/Rofn": ("Does a party have a right of first refusal, first offer or first negotiation? If so, over what and on what terms?", CLAUSE),
    "Change Of Control": ("What happens if a party undergoes a change of control, such as a merger or a sale of its business: can the other party terminate, or is consent or notice required?", CLAUSE),
    "Anti-Assignment": ("Can a party assign the agreement to a third party, or is consent or notice required?", CLAUSE),
    "Revenue/Profit Sharing": ("Is a party required to share revenue or profits with the other party? If so, on what basis?", CLAUSE),
    "Price Restrictions": ("Is a party restricted in raising or lowering its prices? If so, how?", CLAUSE),
    "Minimum Commitment": ("Is a party required to buy a minimum quantity or amount, or meet a minimum per period? If so, what is the minimum?", CLAUSE),
    "Volume Restriction": ("Is there a fee increase, consent requirement or other consequence if a party's use exceeds a certain threshold? If so, what is it?", CLAUSE),
    "Ip Ownership Assignment": ("Does intellectual property created by one party become the property of the other party? If so, under what terms?", CLAUSE),
    "Joint Ip Ownership": ("Does the agreement provide for joint or shared ownership of intellectual property? If so, what does it say?", CLAUSE),
    "License Grant": ("Does one party grant the other a license? If so, what is licensed and on what terms?", CLAUSE),
    "Non-Transferable License": ("Is a party restricted from transferring or sublicensing the license it receives? If so, what is the restriction?", CLAUSE),
    "Affiliate License-Licensor": ("Does the license include intellectual property of the licensor's affiliates, or a grant by those affiliates? If so, what does it provide?", CLAUSE),
    "Affiliate License-Licensee": ("Does the license extend to the licensee's affiliates? If so, on what terms?", CLAUSE),
    "Unlimited/All-You-Can-Eat-License": ("Is a party granted an unlimited, enterprise-wide or all-you-can-eat usage license? If so, what does it cover?", CLAUSE),
    "Irrevocable Or Perpetual License": ("Is any license granted under the agreement irrevocable or perpetual? If so, which license and on what terms?", CLAUSE),
    "Source Code Escrow": ("Is a party required to deposit source code in escrow for release to the other party on certain events? If so, what are the terms?", CLAUSE),
    "Post-Termination Services": ("What obligations continue after the agreement terminates or expires, such as transition services, payments, transfers or wind-down duties?", CLAUSE),
    "Audit Rights": ("Does a party have the right to audit the other party's books, records or premises? If so, on what terms?", CLAUSE),
    "Uncapped Liability": ("Is any party's liability uncapped, for example for particular breaches such as IP infringement or confidentiality? If so, which liabilities?", CLAUSE),
    "Cap On Liability": ("Does the agreement cap a party's liability or limit the time to bring claims? If so, what is the cap or limit?", CLAUSE),
    "Liquidated Damages": ("Does the agreement provide for liquidated damages or a termination fee? If so, how much and when?", CLAUSE),
    "Warranty Duration": ("How long does any warranty against defects or errors last?", CLAUSE),
    "Insurance": ("Is a party required to maintain insurance for the benefit of the other party? If so, what coverage?", CLAUSE),
    "Covenant Not To Sue": ("Is a party restricted from challenging the other party's intellectual property or from bringing certain claims against it? If so, what is the restriction?", CLAUSE),
    "Third Party Beneficiary": ("Does anyone who is not a party to the agreement benefit from it or have the right to enforce it? If so, who and how?", CLAUSE),
}


def question_for(category: str) -> str:
    return QUESTIONS[category][0]


def answer_type(category: str) -> str:
    return QUESTIONS[category][1]
