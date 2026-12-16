import pam
import queue
import threading
import traceback

class Main:
    """
    Example authenticator for the CHAMPSS Timing web application.
    This class handles user authentication with a password stored in an environment variable.
    """

    NAME = "CHIME Account"
    AUTH_FIELDS = [
        {
            "name": "Username",
            "id": "username",
            "type": "default"
        },
        {
            "name": "Password",
            "id": "password",
            "type": "hidden"
        }
    ]

    def __init__(self):
        """
        Initialize the authenticator.
        """

        # All PAM logins run in one long-lived worker thread (see __pam_worker)
        self.pam_jobs = queue.Queue()
        threading.Thread(target=self.__pam_worker, daemon=True).start()

    def __pam_worker(self):
        """
        Run the PAM logins one at a time in this long-lived thread (it never exits).

        Some PAM modules (e.g., pam_sss.so of SSSD) register a per-thread clean-up function, and PAM unloads the modules at the end of each login (pam_end).
        If a login ran in a request thread, the clean-up function would be called when that thread exits, after the module was unloaded,
        which crashes the whole server (segmentation fault right after a login).
        Running the logins one at a time also avoids sharing a PAM handle between threads.
        """

        while True:
            username, password, reply = self.pam_jobs.get()
            try:
                # A new PAM object for each login (it keeps the handle of its login)
                reply.put(pam.pam().authenticate(username, password))
            except Exception:
                # Keep the worker alive (e.g., python-pam rejects some characters in the username or password)
                traceback.print_exc()
                reply.put(False)

    def authenticate(self, **kwargs):
        """
        Authenticate the user based on the provided credentials.
        Parameters
        ----------
        kwargs : dict
            The keyword arguments containing the authentication fields.
        Returns
        -------
        bool
            True if authentication is successful, False otherwise.
        """

        # Hand the login over to the PAM worker thread and wait for the result
        reply = queue.Queue(maxsize=1)
        self.pam_jobs.put((kwargs.get("username"), kwargs.get("password"), reply))
        return reply.get()
