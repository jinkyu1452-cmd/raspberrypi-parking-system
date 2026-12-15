"""주차 업무 로직. GUI 및 실제 GPIO와 분리된 교육용 시뮬레이터."""
import re
import sqlite3
import time


def calculate_fee(seconds):
    """10분 무료, 이후 시작된 10분마다 500원. 600초=0, 601초=500."""
    extra = max(0, int(seconds) - 600)
    return ((extra + 599) // 600) * 500


class Parking:
    def __init__(self, path, clock=time.time):
        self.clock = clock
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS visits (
                id INTEGER PRIMARY KEY,
                plate TEXT NOT NULL,
                entered INTEGER NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('PARKED','WAITING','PAID','EXITED')),
                paid_at INTEGER,
                amount INTEGER,
                exited INTEGER
            );
            CREATE UNIQUE INDEX IF NOT EXISTS active_plate
                ON visits(plate) WHERE status != 'EXITED';
            CREATE UNIQUE INDEX IF NOT EXISTS one_exit_lane
                ON visits((1)) WHERE status IN ('WAITING','PAID');
        ''')

    def rows(self):
        return [dict(r) for r in self.db.execute('SELECT * FROM visits ORDER BY id DESC')]

    def current(self):
        r = self.db.execute("SELECT * FROM visits WHERE status IN ('WAITING','PAID')").fetchone()
        return dict(r) if r else None

    def enter(self, plate, demo=False):
        plate = re.sub(r'\s+', '', plate)
        if not re.fullmatch(r'[0-9가-힣A-Za-z-]{2,15}', plate):
            raise ValueError('차량 번호를 2~15자의 숫자·한글·영문·하이픈으로 입력하세요.')
        try:
            with self.db:
                self.db.execute('INSERT INTO visits(plate,entered,status) VALUES(?,?,?)',
                                (plate, int(self.clock()) - (3900 if demo else 0), 'PARKED'))
        except sqlite3.IntegrityError:
            raise ValueError('이미 주차 중인 차량 번호입니다.') from None

    def approach(self, visit_id):
        with self.db:
            if self.current():
                raise ValueError('출구에 다른 차량이 있습니다. 출차 또는 접근 취소부터 하세요.')
            cur = self.db.execute("UPDATE visits SET status='WAITING' WHERE id=? AND status='PARKED'",
                                  (visit_id,))
            if cur.rowcount != 1:
                raise ValueError('주차 중인 차량을 선택하세요.')

    def quote(self):
        r = self.current()
        if not r:
            return None
        end = r['paid_at'] if r['paid_at'] is not None else int(self.clock())
        if end < r['entered']:
            raise ValueError('시스템 시간이 입차 시간보다 과거입니다. 시간을 확인하세요.')
        seconds = end - r['entered']
        return r, seconds, r['amount'] if r['amount'] is not None else calculate_fee(seconds)

    def pay(self, expected_amount):
        with self.db:
            q = self.quote()
            if not q or q[0]['status'] != 'WAITING':
                raise ValueError('결제를 기다리는 차량이 없습니다.')
            r, seconds, amount = q
            if amount != expected_amount:
                raise ValueError('대기 중 요금이 변경됐습니다. 갱신된 금액을 확인하고 다시 결제하세요.')
            self.db.execute("UPDATE visits SET status='PAID', paid_at=?, amount=? WHERE id=?",
                            (r['entered'] + seconds, amount, r['id']))

    def cancel(self):
        with self.db:
            cur = self.db.execute("UPDATE visits SET status='PARKED' WHERE status='WAITING'")
            if cur.rowcount != 1:
                raise ValueError('결제 전 접근 대기 상태에서만 취소할 수 있습니다.')

    def pass_and_clear(self):
        """모의 통과 완료 + 차단봉 아래 비어 있음 이벤트."""
        with self.db:
            cur = self.db.execute("UPDATE visits SET status='EXITED', exited=? WHERE status='PAID'",
                                  (int(self.clock()),))
            if cur.rowcount != 1:
                raise ValueError('결제가 완료되지 않아 출차할 수 없습니다.')

    def close(self):
        self.db.close()
